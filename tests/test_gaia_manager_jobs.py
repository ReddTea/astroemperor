"""OS service installation preserves schedules and never duplicates uncertain work."""
from contextlib import redirect_stdout
import io
import hashlib
import fcntl
import json
import os
from pathlib import Path
import plistlib
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
import pytest

from tools.gaia_manager import jobs


class JobsTests(unittest.TestCase):
    def test_remote_status_uses_scoped_compression_and_preserves_exact_binary_bytes(self):
        raw=b'{"target":"\xce\xb1","done":{}}\r\n'
        original=list(jobs.SSH)
        with patch.object(jobs,'_bounded_collection_process',return_value=subprocess.CompletedProcess([],0,raw,b'')) as invoke:
            actual=jobs._status_snapshot({'host':'predator','python':'/private/python','root':'/queue with spaces'},17)
        self.assertEqual(actual,raw)
        self.assertIsInstance(actual,bytes)
        self.assertEqual(jobs.SSH,original)
        self.assertIn('Compression=yes',invoke.call_args.args[0])
        self.assertEqual(shlex.split(invoke.call_args.args[0][-1])[-1],'/queue with spaces')
        self.assertFalse(invoke.call_args.kwargs['text'])
        self.assertTrue(invoke.call_args.kwargs['capture_output'])
        self.assertEqual(invoke.call_args.kwargs['timeout'],17)

    def test_remote_status_failure_never_exposes_transport_stderr(self):
        with patch.object(jobs,'_bounded_collection_process',return_value=subprocess.CompletedProcess([],255,b'',b'private sentinel')):
            with self.assertRaisesRegex(RuntimeError,'^Remote worker status transfer failed$'):
                jobs._status_snapshot({'host':'predator','python':'/python','root':'/queue'},17)

    def config(self, root):
        return {'state_root': str(root / 'state'), 'repo_root': str(root / 'repository'),
                'python': '/python/local', 'empress_source': '/source/empress/src',
                'astroemperor_source': '/source/astroemperor/src',
                'download_hosts': {'local': {'root': str(root / 'local queue'), 'python': '/python/local'}}}

    def spool(self, root, host='local'):
        source=root/'source'
        def artifact(name,raw):
            path=source/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(raw)
            return dict(path=name,sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))
        native=artifact('products/123/epoch_astrometry/native.vot',b'original native VOT bytes')
        metadata=artifact('products/123/epoch_astrometry/native.metadata.json',b'{"native":true}')
        archive=artifact('raw/request/attempt-001.response',b'original ZIP bytes')
        receipt=artifact('raw/request/receipt.json',b'{"request":"epoch","http_status":200}')
        saved=dict(artifact=dict(source=native,metadata=metadata,raw_zip=archive,evidence_pins=[receipt]))
        status=dict(schema='gaia-manager-download-worker-v1',host=host,stage='running',
                    done={'123:epoch_astrometry':saved},updated_utc='2026-12-04T01:00:00Z')
        (source/'status.json').write_text(json.dumps(status))
        (source/'.esa_session.json').write_text('private sentinel never collected')
        return source,status,artifact

    def collected(self, config, host, settings):
        result=jobs._collect_host(config,host,settings)
        root=Path(result['path']);status=json.loads((root/'status.json').read_text())
        return result,root,status

    def test_local_collection_is_self_contained_and_uses_one_frozen_status(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);config=self.config(root)
            source,status,artifact=self.spool(root)
            initial=(source/'status.json').read_bytes()
            def freeze(settings,timeout):
                (source/'status.json').write_text(json.dumps({**status,'done':{}}))
                return initial
            with patch.object(jobs,'_status_snapshot',side_effect=freeze):
                result,spool,observed=self.collected(config,'local',{'root':str(source)})
            self.assertEqual(result['coherent_done'],1)
            self.assertEqual((spool/'inputs/source-status.json').read_bytes(),initial)
            self.assertEqual(set(observed['done']),{'123:epoch_astrometry'})
            for item in jobs._pins(observed['done']['123:epoch_astrometry']['artifact']):
                self.assertTrue(item['path'].startswith('objects/'))
                self.assertEqual(jobs._hash(spool/item['path']),item['sha256'])
            self.assertFalse(any('esa_session' in str(p.relative_to(spool)) for p in spool.rglob('*')))
            self.assertEqual(json.loads((source/'status.json').read_text())['done'],{})

    def test_mutated_live_receipt_can_recover_exact_older_bytes_from_central_objects(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);config=self.config(root)
            source,status,artifact=self.spool(root)
            old=status['done']['123:epoch_astrometry']['artifact']['evidence_pins'][0]
            old_raw=(source/old['path']).read_bytes()
            central=Path(config['state_root'])/'objects'/old['sha256']/'payload.json'
            central.parent.mkdir(parents=True);central.write_bytes(old_raw)
            newer=b'{"request":"newer attempt","http_status":200}'
            (source/old['path']).write_bytes(newer)
            second=json.loads(json.dumps(status['done']['123:epoch_astrometry']))
            second['artifact']['evidence_pins'][0]['sha256']=hashlib.sha256(newer).hexdigest()
            second['artifact']['evidence_pins'][0]['bytes']=len(newer)
            status['done']['124:epoch_astrometry']=second
            (source/'status.json').write_text(json.dumps(status))
            result,spool,observed=self.collected(config,'local',{'root':str(source)})
            self.assertEqual(result['coherent_done'],2)
            pins=[row['artifact']['evidence_pins'][0] for row in observed['done'].values()]
            self.assertEqual({(spool/pin['path']).read_bytes() for pin in pins},{old_raw,newer})
            self.assertEqual((source/old['path']).read_bytes(),newer)

    def test_tap_proof_derivation_preserves_original_proof_raw_response_and_receipt(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);config=self.config(root);source,status,artifact=self.spool(root)
            raw=artifact('raw/catalogue/response.vot',b'unchanged server VOT')
            receipt=artifact('raw/catalogue/receipt.json',b'{"http_status":200}')
            proof=dict(schema='empress-gaia-actual-catalogue-response-reference-v1',raw=raw,receipt=receipt,
                       product='gaia_source',http_status=200,original_server_response_unchanged=True)
            proof_raw=json.dumps(proof).encode();proof_pin=artifact('proofs/original.json',proof_raw)
            status['done']={'123:gaia_source':{'selection':{'source_response':proof_pin,'rows':[{'source_id':'123'}]}}}
            (source/'status.json').write_text(json.dumps(status))
            result,spool,observed=self.collected(config,'local',{'root':str(source)})
            self.assertEqual(result['coherent_done'],1)
            derived_pin=observed['done']['123:gaia_source']['selection']['source_response']
            derived=json.loads((spool/derived_pin['path']).read_text())
            self.assertEqual((spool/derived['raw']['path']).read_bytes(),b'unchanged server VOT')
            self.assertEqual((spool/derived['receipt']['path']).read_bytes(),b'{"http_status":200}')
            self.assertEqual((spool/derived['collector_original_worker_proof']['path']).read_bytes(),proof_raw)
            self.assertNotEqual(derived_pin['sha256'],proof_pin['sha256'])
            self.assertEqual((source/'proofs/original.json').read_bytes(),proof_raw)

    def test_missing_corrupt_or_private_artifact_never_enters_done_snapshot(self):
        for problem in ('missing','corrupt','private'):
            with self.subTest(problem=problem),tempfile.TemporaryDirectory() as temporary:
                root=Path(temporary);config=self.config(root);source,status,artifact=self.spool(root)
                pin=status['done']['123:epoch_astrometry']['artifact']['evidence_pins'][0]
                if problem=='missing':(source/pin['path']).unlink()
                elif problem=='corrupt':(source/pin['path']).write_bytes(b'partial changing receipt')
                else:
                    private=source/'.esa_session.json'
                    pin.update(path='.esa_session.json',sha256=jobs._hash(private))
                    (source/'status.json').write_text(json.dumps(status))
                result,spool,observed=self.collected(config,'local',{'root':str(source)})
                self.assertEqual(result['status'],'partial')
                self.assertEqual(result['incomplete_done'],1)
                self.assertEqual(observed['done'],{})

    def test_remote_transfer_requests_only_exact_pins_and_rejects_partial_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);config=self.config(root);source,status,artifact=self.spool(root,host='predator')
            settings=dict(root=str(source),host='predator',python='/python')
            requested=[]
            def transfer(command,**kwargs):
                self.assertLessEqual(kwargs['timeout'],180)
                listing=next(arg.split('=',1)[1] for arg in command if arg.startswith('--files-from='))
                names=Path(listing).read_text().splitlines();requested.extend(names)
                destination=Path(command[-1])
                for name in names:
                    target=destination/name;target.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copyfile(source/name,target)
                    if name.endswith('receipt.json'):target.write_bytes(b'partial receipt')
                return subprocess.CompletedProcess(command,0,'','')
            with patch.object(jobs,'_status_snapshot',return_value=(source/'status.json').read_bytes()), \
                 patch.object(jobs,'_bounded_collection_process',side_effect=transfer):
                result,spool,observed=self.collected(config,'predator',settings)
            self.assertEqual(observed['done'],{})
            self.assertEqual(set(requested),{pin['path'] for pin in jobs._pins(status['done']['123:epoch_astrometry']['artifact'])})
            self.assertNotIn('.esa_session.json',requested)
            self.assertTrue(all(name.split('/')[0] in {'products','raw'} for name in requested))

    def test_all_host_collectors_run_in_parallel_and_one_failure_keeps_prior_snapshot(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);config=self.config(root)
            state=Path(config['state_root']);state.mkdir()
            config['download_hosts']={host:{'root':'/remote/'+host} for host in ('local','sirius','predator')}
            prior={'path':'/preserved/predator','status_sha256':'old','source_status_sha256':'old','coherent_done':9,'source_done':9}
            (state/'collection-spools.json').write_text(json.dumps({'hosts':{'predator':prior}}))
            barrier=threading.Barrier(3)
            def collect(config,host,settings):
                barrier.wait(timeout=3)
                if host=='predator':raise subprocess.TimeoutExpired('ssh',30)
                return dict(status='collected',path='/new/'+host,status_sha256=host,source_status_sha256=host,
                            coherent_done=1,source_done=1)
            with patch.object(jobs,'_collect_host',side_effect=collect):
                result=jobs.collect_downloads(config)
            current=json.loads((state/'collection-spools.json').read_text())
            self.assertEqual(current['hosts']['predator'],prior)
            self.assertEqual(set(current['hosts']),{'local','sirius','predator'})
            self.assertTrue(result['predator']['retained_prior_snapshot'])
            self.assertEqual(result['sirius']['status'],'collected')

    def test_collection_registry_rejects_mutated_status(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);config=self.config(root);source,status,artifact=self.spool(root)
            config['download_hosts']={'local':{'root':str(source)}}
            jobs.collect_downloads(config)
            spools=jobs.collection_spools(config)
            self.assertEqual(len(spools),1)
            (spools[0]/'status.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'snapshot changed'):
                jobs.collection_spools(config)

    def test_timed_out_transfer_still_commits_verified_received_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);config=self.config(root);source,status,artifact=self.spool(root,host='sirius')
            settings=dict(root=str(source),host='sirius',python='/python')
            observed=[]
            def transfer(command,**kwargs):
                observed.append(kwargs['timeout'])
                listing=next(arg.split('=',1)[1] for arg in command if arg.startswith('--files-from='))
                for name in Path(listing).read_text().splitlines():
                    target=Path(command[-1])/name;target.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copyfile(source/name,target)
                raise subprocess.TimeoutExpired(command,kwargs['timeout'])
            with patch.object(jobs,'_status_snapshot',return_value=(source/'status.json').read_bytes()), \
                 patch.object(jobs,'_bounded_collection_process',side_effect=transfer):
                result,spool,observed_status=self.collected(config,'sirius',settings)
            self.assertEqual(result['coherent_done'],1)
            self.assertEqual(len(observed),1)
            self.assertLessEqual(observed[0],165)
            self.assertEqual(result['transfers'][0]['error_class'],'TimeoutExpired')
            self.assertEqual(len(observed_status['done']),1)

    def test_aip_assignment_stages_provider_module_but_never_copies_token_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);config=self.config(root)
            Path(config['state_root']).mkdir()
            config.update(download_provider='gaia_aip',epoch_batch_size=500,esa_fallback=False,
                          download_queue_id='candidate-queue')
            settings=dict(host='sirius',root='/work/reddtea/candidate/downloads',python='/python',
                          aip_token_file='/home/reddtea/private/token',session='/home/reddtea/private/session')
            commands=[];schedules=[]
            with patch.object(jobs,'command',side_effect=lambda argv,**kwargs:commands.append(argv) or ''), \
                 patch.object(jobs,'_cron',side_effect=lambda *args:schedules.append(args) or {}), \
                 patch.object(jobs,'refresh_sessions') as esa:
                jobs._deploy_worker(config,'sirius',settings,[{'source_id':'1','product':'epoch_astrometry'}])
            assignment=json.loads((Path(config['state_root'])/'download-bundles/sirius/assignment.json').read_text())
            self.assertEqual(assignment['provider'],'gaia_aip')
            self.assertEqual(assignment['epoch_batch_size'],500)
            self.assertEqual(assignment['aip_token_file'],settings['aip_token_file'])
            esa.assert_not_called()
            copies=[argv for argv in commands if argv[0]=='rsync']
            self.assertTrue(any(any(str(arg).endswith('/aip.py') for arg in argv) for argv in copies))
            self.assertTrue(any(any(str(arg).endswith('/aip_validation.py') for arg in argv) for argv in copies))
            self.assertTrue(any(any(str(arg).endswith('/acquisition.py') for arg in argv) for argv in copies))
            self.assertFalse(any(settings['aip_token_file'] in argv for argv in copies))
            self.assertEqual(schedules[0][2],'# gaia-manager-download-sirius-candidate-queue')

    def test_unavailable_aip_proof_keeps_original_async_creation_receipt(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);config=self.config(root);source,status,artifact=self.spool(root)
            raw=artifact('raw/catalogue/availability.vot',b'original availability flag false')
            receipt=artifact('raw/catalogue/receipt.json',b'{"status_code":200}')
            creation=artifact('raw/catalogue/create-receipt.json',b'{"status_code":303,"location":"/jobs/123"}')
            proof=dict(schema='empress-gaia-actual-catalogue-response-reference-v1',raw=raw,receipt=receipt,
                       provider='gaia_aip',aip_creation_receipt=creation,product='epoch_astrometry')
            original=artifact('proofs/availability.json',json.dumps(proof).encode())
            status['done']={'123:epoch_astrometry':{'unavailable':True,
                'availability_selection':{'source_response':original,'rows':[{'source_id':'123','has_epoch_astrometry':False}]}}}
            (source/'status.json').write_text(json.dumps(status))
            result,spool,observed=self.collected(config,'local',{'root':str(source)})
            self.assertEqual(result['coherent_done'],1)
            saved=observed['done']['123:epoch_astrometry']
            self.assertTrue(saved['unavailable'])
            copied=json.loads((spool/saved['availability_selection']['source_response']['path']).read_text())
            for name,pin in (('raw',raw),('receipt',receipt),('aip_creation_receipt',creation)):
                self.assertEqual(jobs._hash(spool/copied[name]['path']),pin['sha256'])
            self.assertEqual((spool/copied['collector_original_worker_proof']['path']).read_bytes(),
                             (source/original['path']).read_bytes())

    def test_aip_native_collection_admits_only_public_artifact_and_contract_closure(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);config=self.config(root);source,status,artifact=self.spool(root)
            native=status['done']['123:epoch_astrometry']['artifact']
            native.update(provider='gaia_aip',raw_delivery=artifact('aip/raw/query-id/result.response',b'original AIP epochs'),
                contract=artifact('aip-contract/contract.json',b'public documented contract'),
                contract_documents={name:artifact('aip-contract/'+name,b'public '+name.encode())
                                    for name in jobs._AIP_PUBLIC_CONTRACT if name.endswith('.html')},
                evidence_pins=[artifact('aip/raw/query-id/create.receipt.json',b'original public creation receipt'),
                               artifact('aip/jobs/recoveries/'+('a'*64)+'.json',b'original immutable creation recovery'),
                               artifact('aip/jobs/snapshots/request.json',b'original immutable job snapshot')])
            (source/'status.json').write_text(json.dumps(status))
            result,spool,observed=self.collected(config,'local',{'root':str(source)})
            self.assertEqual(result['coherent_done'],1)
            for pin in jobs._pins(observed['done']['123:epoch_astrometry']['artifact']):
                self.assertEqual(jobs._hash(spool/pin['path']),pin['sha256'])
            for forbidden in ('aip/token.json','aip/credentials.json','aip/jobs/current.json',
                              'aip/jobs/recoveries/live.json',
                              'aip-contract/token.json','aip-contract/private/contract.json',
                              'aip/raw/.private/response','aip/raw/../token.json'):
                with self.assertRaises(ValueError):jobs._portable_path(forbidden,str(source))

    def test_candidate_discovery_timer_is_bounded_and_keeps_token_value_out_of_plist(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);config=self.config(root);Path(config['state_root']).mkdir()
            config.update(candidate_acquisition_plan='/candidate/current.json',aip_token_file='/private/token.json')
            with patch.object(Path,'home',return_value=root/'home'), \
                 patch('subprocess.run',return_value=subprocess.CompletedProcess([],0,b'',b'')):
                receipts=jobs.install_local_timer(config,root/'config.json')
            entry=next(row for row in receipts if row['label']=='org.reddtea.gaia-candidate-discovery')
            plist=plistlib.loads(Path(entry['path']).read_bytes());argv=plist['ProgramArguments']
            self.assertEqual(plist['StartInterval'],1800)
            self.assertEqual(argv[:4],['/python/local','-B','-m','tools.gaia_manager.candidates'])
            self.assertEqual(argv[-2:],['--max-seconds','1500'])
            self.assertIn('--discover',argv);self.assertIn('--follow',argv)
            self.assertEqual(argv[argv.index('--token-file')+1],'/private/token.json')

    def test_optional_raw_retention_timer_keeps_existing_periods_and_queue_suffix(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);config=self.config(root);Path(config['state_root']).mkdir()
            config.update(download_queue_id='candidates',raw_retention_interval_seconds=900,
                download_watchdog_interval_seconds=120,candidate_acquisition_plan='/candidate/current.json',
                aip_token_file='/private/token.json')
            with patch.object(Path,'home',return_value=root/'home'), \
                 patch.object(jobs.subprocess,'run',return_value=subprocess.CompletedProcess([],0,b'',b'')):
                receipts=jobs.install_local_timer(config,root/'config.json')
            labels={row['label']:row for row in receipts}
            raw=labels['org.reddtea.gaia-raw-retention-candidates']
            plist=plistlib.loads(Path(raw['path']).read_bytes())
            self.assertEqual(plist['ProgramArguments'],['/python/local','-B','-m',
                'tools.gaia_manager.raw_recovery','--config',str(root/'config.json'),'--budget-seconds','600'])
            self.assertEqual(plist['StartInterval'],900)
            self.assertFalse(plist['RunAtLoad'])
            self.assertEqual(plist['WorkingDirectory'],config['repo_root'])
            self.assertEqual(labels['org.reddtea.gaia-download-watchdog-candidates']['interval_seconds'],120)
            for name in ('gaia-manager','gaia-download','gaia-candidate-discovery'):
                self.assertEqual(labels['org.reddtea.'+name+'-candidates']['interval_seconds'],1800)

    def test_invalid_raw_retention_interval_never_invokes_launchctl(self):
        for interval in (True,0,900.0,86401):
            with self.subTest(interval=interval),tempfile.TemporaryDirectory() as temporary:
                root=Path(temporary);config=self.config(root)
                config['raw_retention_interval_seconds']=interval
                with patch.object(Path,'home',return_value=root/'home'),patch.object(jobs.subprocess,'run') as execute:
                    with self.assertRaisesRegex(ValueError,'Raw retention interval'):
                        jobs.install_local_timer(config,root/'config.json')
                execute.assert_not_called()

    def test_aip_without_esa_fallback_does_not_load_native_credentials(self):
        result=jobs.refresh_sessions({'download_provider':'gaia_aip','esa_fallback':False})
        self.assertEqual(result['esa_authentication_refresh'],'disabled_by_configuration')

    def test_parallel_deployment_keeps_failed_hosts_exclusive_assignments(self):
        from tools.gaia_manager import acquisition,downloads
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);config=self.config(root);config['campaign_plan']='/unused/plan'
            config['download_hosts']={host:{'root':'/remote/'+host} for host in ('local','sirius','predator')}
            assigned={host:[{'source_id':str(index),'product':'epoch_astrometry','targets':['Target'+str(index)]}]
                      for index,host in enumerate(config['download_hosts'],1)}
            plan=dict(assignments=assigned,pending_pairs=3,completed_pairs=0,disjoint=True)
            barrier=threading.Barrier(3)
            def deploy(config,host,settings,tasks):
                barrier.wait(timeout=3)
                if host=='predator':raise OSError('unavailable host')
                return {'host':host,'status':'started','tasks':len(tasks)}
            with patch.object(downloads,'audit_filed',return_value={'targets':{}}), \
                 patch.object(downloads,'load_campaign',return_value={'targets':{}}), \
                 patch.object(acquisition,'plan_assignments',return_value=plan) as planner, \
                 patch.object(jobs,'_deploy_worker',side_effect=deploy):
                result=jobs.start_downloads(config)
            self.assertIs(planner.call_args.args[0],config)
            self.assertEqual(next(row for row in result['hosts'] if row['host']=='predator')['status'],'pending')
            self.assertEqual(sum(row['status']=='started' for row in result['hosts']),2)
            registry=json.loads((Path(config['state_root'])/'assignments.json').read_text())
            self.assertEqual(registry['assignments'],assigned)

    def test_named_local_queues_have_independent_timer_labels(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);config=self.config(root);Path(config['state_root']).mkdir()
            config['download_queue_id']='candidates'
            with patch.object(Path,'home',return_value=root/'home'), \
                 patch.object(jobs.subprocess,'run',return_value=subprocess.CompletedProcess([],0,b'',b'')):
                receipts=jobs.install_local_timer(config,root/'config.json')
            self.assertEqual({row['label'] for row in receipts},{'org.reddtea.gaia-manager-candidates',
                'org.reddtea.gaia-download-candidates'})

    def test_pin_with_nested_evidence_keeps_its_complete_closure(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);config=self.config(root);source,status,artifact=self.spool(root)
            original=status['done']['123:epoch_astrometry']['artifact']
            status['done']['123:epoch_astrometry']['artifact']={**original['source'],
                'metadata':original['metadata'],'raw_zip':original['raw_zip'],
                'evidence_pins':original['evidence_pins']}
            (source/'status.json').write_text(json.dumps(status))
            result,spool,observed=self.collected(config,'local',{'root':str(source)})
            self.assertEqual(result['coherent_done'],1)
            normalized=observed['done']['123:epoch_astrometry']['artifact']
            self.assertEqual(len(list(jobs._pins(normalized))),4)
            for pin in jobs._pins(normalized):
                self.assertEqual(jobs._hash(spool/pin['path']),pin['sha256'])

    def test_overlapping_collector_cannot_replace_the_active_snapshot(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);config=self.config(root);state=Path(config['state_root']);state.mkdir()
            with (state/'.collection.lock').open('a+') as guard:
                fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
                with patch.object(jobs,'_collect_host') as collect:
                    self.assertEqual(jobs.collect_downloads(config)['status'],'collection_already_running')
                    collect.assert_not_called()

    def test_collection_timeout_terminates_only_its_owned_process_group(self):
        from unittest.mock import Mock
        process=Mock(pid=12345)
        process.communicate.side_effect=[subprocess.TimeoutExpired('rsync',1),('','')]
        with patch.object(jobs.subprocess,'Popen',return_value=process) as launch, \
             patch.object(jobs.os,'killpg') as terminate:
            with self.assertRaises(subprocess.TimeoutExpired):
                jobs._bounded_collection_process(['rsync','--files-from=list'],timeout=1,capture_output=True,text=True)
        self.assertTrue(launch.call_args.kwargs['start_new_session'])
        terminate.assert_called_once_with(12345,jobs.signal.SIGTERM)

    def test_cron_program_preserves_other_entries_and_writes_newlines(self):
        writes = []
        previous = '1 2 * * * unrelated\n*/30 * * * * old # manager-test\n'

        def execute(argv, **kwargs):
            arguments = shlex.split(argv[-1])
            self.assertEqual(arguments[:2], ['/python', '-c'])
            source, script_arguments = arguments[2], arguments[3:]

            def command(argv, **kwargs):
                if argv == ['crontab', '-l']:
                    return subprocess.CompletedProcess(argv, 0, previous, '')
                writes.append(kwargs['input'])
                return subprocess.CompletedProcess(argv, 0, '', '')

            output = io.StringIO()
            with patch.object(sys, 'argv', ['-c', *script_arguments]), patch('subprocess.run', command), redirect_stdout(output):
                exec(compile(source, '<download-cron>', 'exec'), {})
            return output.getvalue()

        line = '*/30 * * * * replacement # manager-test'
        with patch.object(jobs, 'command', side_effect=execute):
            result = jobs._cron({'host': 'sirius', 'python': '/python'}, line, '# manager-test')
        self.assertTrue(result['installed'])
        self.assertEqual(writes, ['1 2 * * * unrelated\n' + line + '\n'])

    def deploy_sirius(self, temporary):
        root = Path(temporary)
        config = self.config(root)
        Path(config['state_root']).mkdir()
        settings = {'host': 'sirius', 'root': '/work/reddtea/manager/downloads',
                    'python': '/python/sirius', 'session': '/work/reddtea/private/session.json'}
        commands, schedules = [], []
        with patch.object(jobs, 'command', side_effect=lambda argv, **kwargs: commands.append(argv) or ''), \
             patch.object(jobs, 'refresh_sessions', return_value={}), \
             patch.object(jobs, '_cron', side_effect=lambda *args: schedules.append(args) or {}):
            result = jobs._deploy_worker(config, 'sirius', settings, [{'source_id': '123', 'product': 'ap_xp'}])
        return root / 'state' / 'download-bundles' / 'sirius', result, commands, schedules

    def test_sirius_downloads_submit_via_same_locked_owner_on_start_and_cron(self):
        with tempfile.TemporaryDirectory() as temporary:
            bundle, result, commands, schedules = self.deploy_sirius(temporary)
            cron_line = schedules[0][1]
            self.assertTrue(cron_line.startswith('*/30 * * * * '))
            self.assertIn('submit_download.py', cron_line)
            self.assertIn('submit_download.py', commands[-1][-1])
            script = (bundle / 'run_worker.sh').read_text()
            argv = shlex.split(script.splitlines()[-1][len('exec '):])
            self.assertEqual(argv[:4], ['/python/sirius', '-B', '/work/reddtea/manager/downloads/downloads.py', 'worker'])
            self.assertIn('--session', argv)
            pbs = (bundle / 'download.pbs').read_text()
            self.assertIn('#PBS -l walltime=00:29:00', pbs)
            self.assertIn('exec bash /work/reddtea/manager/downloads/run_worker.sh', pbs)
            self.assertTrue(any('ClearAllForwardings=yes' in arg for cmd in commands for arg in cmd))
            self.assertEqual(result['tasks'], 1)

    def run_driver(self, source, root, runner):
        scope = {}
        with patch.object(sys, 'argv', ['submit_download.py', str(root)]), \
             patch('subprocess.run', side_effect=runner), redirect_stdout(io.StringIO()):
            try:
                exec(compile(source, '<download-submit>', 'exec'), scope)
            except SystemExit as exc:
                self.assertEqual(exc.code, 0)
            finally:
                if 'guard' in scope:
                    scope['guard'].close()

    def test_sirius_active_or_unknown_submission_is_not_duplicated(self):
        with tempfile.TemporaryDirectory() as temporary:
            bundle, _, _, _ = self.deploy_sirius(temporary)
            source = (bundle / 'submit_download.py').read_text()
            runtime = Path(temporary) / 'runtime'
            runtime.mkdir()
            state = runtime / 'download-job.json'
            commands = []

            def runner(argv, **kwargs):
                commands.append(argv)
                return subprocess.CompletedProcess(argv, 0, 'job_state = R\n', '')

            state.write_text(json.dumps({'status': 'submitted', 'job_id': '123.sirius'}))
            self.run_driver(source, runtime, runner)
            self.assertEqual(len(commands), 1)
            self.assertTrue(commands[0][0].endswith('qstat'))
            state.write_text(json.dumps({'status': 'submitting'}))
            self.run_driver(source, runtime, runner)
            self.assertEqual(len(commands), 1)

    def test_sirius_timeout_leaves_claim_that_prevents_repeated_qsub(self):
        with tempfile.TemporaryDirectory() as temporary:
            bundle, _, _, _ = self.deploy_sirius(temporary)
            source = (bundle / 'submit_download.py').read_text()
            runtime = Path(temporary) / 'runtime'
            runtime.mkdir()

            def runner(argv, **kwargs):
                raise subprocess.TimeoutExpired(argv, 30)

            with self.assertRaises(subprocess.TimeoutExpired):
                self.run_driver(source, runtime, runner)
            self.assertEqual(json.loads((runtime / 'download-job.json').read_text())['status'], 'submitting')
            with patch('subprocess.run') as command:
                self.run_driver(source, runtime, command)
                command.assert_not_called()

    def test_local_timer_records_explicit_interpreter_working_directory_and_interval(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = self.config(root)
            Path(config['state_root']).mkdir()
            with patch.object(Path, 'home', return_value=root / 'home'), \
                 patch('subprocess.run', return_value=subprocess.CompletedProcess([], 0, b'', b'')):
                receipts = jobs.install_local_timer(config, root / 'config.json')
            self.assertEqual(len(receipts), 2)
            for receipt in receipts:
                plist = plistlib.loads(Path(receipt['path']).read_bytes())
                self.assertEqual(plist['StartInterval'], 1800)
                self.assertFalse(plist['RunAtLoad'])
                self.assertEqual(plist['WorkingDirectory'], config['repo_root'])
                self.assertIn('PYTHONPATH', plist['EnvironmentVariables'])
            manager = plistlib.loads(Path(receipts[0]['path']).read_bytes())
            self.assertEqual(manager['ProgramArguments'][:3], ['/python/local', '-B', '-m'])


def test_completed_download_revocation_keeps_pending_owners(tmp_path, monkeypatch):
    local = tmp_path/'local'
    local.mkdir()
    state = tmp_path/'state'
    config = {'state_root':str(state),'download_hosts':{
        'local':{'root':str(local)},
        'sirius':{'root':'/work/reddtea/downloads','host':'sirius','python':'/python'}}}
    tasks = {'local':[{'source_id':'1','product':'ap_rvs','targets':['A']},
                      {'source_id':'2','product':'epoch_astrometry','targets':['B']}],
             'sirius':[{'source_id':'3','product':'epoch_photometry','targets':['C']}]}
    jobs.write_json(state/'assignments.json',{'assignments':tasks,'pending_pairs':3})
    for host,rows in tasks.items():
        jobs.write_json(state/'download-bundles'/host/'assignment.json',{'host':host,'tasks':rows})
    sent = []
    def fake_command(argv, **kwargs):
        program = shlex.split(argv[-1])
        compile(program[3],'<assignment-revocation>','exec')
        sent.append(json.loads(kwargs['input']))
        return ''
    monkeypatch.setattr(jobs,'command',fake_command)
    result = jobs.update_download_assignments(config,{('1','ap_rvs'),('3','epoch_photometry')})
    registry = json.loads((state/'assignments.json').read_text())
    assert result['pending_pairs']==1
    assert registry['assignments']['local']==[tasks['local'][1]]
    assert registry['assignments']['sirius']==[]
    assert sent[0]['host']=='sirius' and sent[0]['tasks']==[]
    assert json.loads((local/'assignment.json').read_text())['tasks']==[tasks['local'][1]]


def test_candidate_discovery_expansion_updates_queues_and_keeps_failed_host_owner(tmp_path, monkeypatch):
    from tools.gaia_manager import acquisition,downloads
    monkeypatch.setattr(downloads,'PRODUCTS',('epoch_astrometry','gaia_source'))
    local=tmp_path/'local';local.mkdir();state=tmp_path/'state'
    campaign=tmp_path/'campaign.json';candidate=tmp_path/'candidates.json'
    campaign.write_text(json.dumps({'targets':{'Confirmed':{'selected_source_id':'1'},
                                               'Unconfirmed':{'selected_source_id':None}}}))
    candidate.write_text(json.dumps({'target_order':['Unconfirmed'],'targets':{
        'Unconfirmed':{'candidate_source_ids':[str(i) for i in range(2,12)]}}}))
    config={'state_root':str(state),'campaign_plan':str(campaign),'candidate_acquisition_plan':str(candidate),
            'download_hosts':{'local':{'root':str(local)},
                              'sirius':{'root':'/remote/queue','host':'sirius','python':'/python'}}}
    old={'local':[{'source_id':'2','product':'epoch_astrometry','targets':['Unconfirmed']}],
         'sirius':[{'source_id':'1','product':'epoch_astrometry','targets':['Confirmed']},
                   {'source_id':'1','product':'gaia_source','targets':['Confirmed']} ]}
    retained=[['2','gaia_source']]
    jobs.write_json(state/'assignments.json',{'assignments':old,'pending_pairs':3,
                                             'retained_source_products':retained})
    for host,rows in old.items():
        jobs.write_json(state/'download-bundles'/host/'assignment.json',
                        {'host':host,'tasks':rows,'provider':'gaia_aip','aip_token_file':'/private/token'})
    completed={('1','gaia_source')};sent=[]
    def unavailable(argv,**kwargs):
        sent.append(json.loads(kwargs['input']))
        raise subprocess.TimeoutExpired('ssh',45)
    monkeypatch.setattr(jobs,'command',unavailable)
    monkeypatch.setattr(jobs,'_deploy_worker',lambda *a,**k:pytest.fail('maintenance must not redeploy code'))
    result=jobs.update_download_assignments(config,completed)
    first=json.loads((state/'assignments.json').read_text())
    assert result['status']=='partial'
    assert first['assignments']['sirius']==old['sirius']
    assert first['retained_source_products']==retained
    assert len(first['assignments']['local'])>1
    assert any(row['source_id']=='2' and row['product']=='epoch_astrometry'
               for row in first['assignments']['local'])
    # Retry with the same discovery scope. Existing and newly admitted owners
    # must survive a failed peer, with no source/product duplicated elsewhere.
    def confirmed(argv,**kwargs):
        program=shlex.split(argv[-1]);compile(program[3],'<atomic-assignment>','exec')
        sent.append(json.loads(kwargs['input']));return ''
    monkeypatch.setattr(jobs,'command',confirmed)
    result=jobs.update_download_assignments(config,completed)
    registry=json.loads((state/'assignments.json').read_text())
    assert result['status']=='updated'
    actual=[(row['source_id'],row['product']) for rows in registry['assignments'].values() for row in rows]
    assert len(actual)==len(set(actual))==20
    assert ('1','gaia_source') not in actual and ('2','gaia_source') not in actual
    assert any(row['source_id']=='1' for row in registry['assignments']['sirius'])
    assert first['assignments']['local']==registry['assignments']['local']
    assert sent[-1]['provider']=='gaia_aip' and sent[-1]['aip_token_file']=='/private/token'
    assert json.loads((local/'assignment.json').read_text())['tasks']==registry['assignments']['local']


def test_download_install_and_maintenance_share_nonblocking_assignment_lock(tmp_path, monkeypatch):
    from tools.gaia_manager import downloads
    config={'state_root':str(tmp_path)}
    monkeypatch.setattr(downloads,'audit_filed',lambda *a:pytest.fail('locked installer may not audit or mutate'))
    with (tmp_path/'.assignments.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert jobs.start_downloads(config)['status']=='download_assignments_already_running'
        assert jobs.update_download_assignments(config,set())['status']=='download_assignments_already_running'


def test_start_downloads_reserves_verified_retained_and_candidate_completed_pairs(tmp_path, monkeypatch):
    from tools.gaia_manager import acquisition,downloads
    config={'state_root':str(tmp_path/'state'),'campaign_plan':'/unused',
            'download_hosts':{'local':{'root':str(tmp_path/'queue')}}}
    def pinned(name):
        path=tmp_path/name;path.write_text(name)
        return downloads._pin(path)
    inventory={'entries':[{'source_id':'2','product':'EPOCH_ASTROMETRY',
        'native_validation':{'validation_status':'verified_raw_contract'},
        'source':pinned('native.vot'),'metadata':pinned('metadata.json'),'raw_zip':pinned('delivery.zip')}]}
    jobs.write_json(Path(config['state_root'])/'epoch-inventory.json',inventory)
    monkeypatch.setattr(downloads,'audit_filed',lambda c:{'targets':{},
        'provisional_candidates':{'completed_source_products':[['3','gaia_source']]}})
    monkeypatch.setattr(downloads,'load_campaign',lambda path:{'targets':{}})
    def plan(config,done,**kwargs):
        assert done=={('2','epoch_astrometry'),('3','gaia_source')}
        return {'assignments':{'local':[]},'pending_pairs':0,'completed_pairs':len(done)}
    monkeypatch.setattr(acquisition,'plan_assignments',plan)
    monkeypatch.setattr(jobs,'_deploy_worker',lambda *args:{'host':'local','status':'started'})
    jobs.start_downloads(config)
    registry=json.loads((Path(config['state_root'])/'assignments.json').read_text())
    assert registry['retained_source_products']==[['2','epoch_astrometry']]
    assert registry['retained_pairs_reserved_for_filing']==1


if __name__ == '__main__':
    unittest.main()
