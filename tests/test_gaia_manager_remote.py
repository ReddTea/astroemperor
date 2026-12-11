"""The durable remote queue must not confuse scientific outcomes or duplicate jobs."""
from pathlib import Path
from contextlib import redirect_stdout
import fcntl
import io
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

from tools.gaia_manager import cloak_worker as worker
from tools.gaia_manager import remote


class RemoteQueueTests(unittest.TestCase):
    def test_paused_queue_reconciles_existing_jobs_without_submission(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, fixtures = self.five(temporary)
            _, directory, job = fixtures[0]
            job.update(status='cloaking',job_id='123.sirius')
            worker.emit(directory/'job.json',job)
            calls=[]
            def runner(command,**kwargs):
                calls.append(command)
                self.assertTrue(command[0].endswith('qstat'))
                return subprocess.CompletedProcess(command,0,'    job_state = R\n','')
            records=worker.tick(root,{'submissions_enabled':False,'concurrency':0},run=runner)
            self.assertEqual(sum(r['status']=='cloaking' for r in records),1)
            self.assertEqual(sum(r['status']=='ready' for r in records),4)
            self.assertEqual(len(calls),1)
            self.assertEqual(worker.batch_records(root),[])
            self.assertEqual(json.loads((root/'last_tick.json').read_text())['status'],'submissions_paused')

    def test_paused_remote_adapter_blocks_admission_and_only_reconciles(self):
        config={'sirius':{'submissions_enabled':False}}
        self.assertEqual(remote.configuration(config)['concurrency'],0)
        with patch.object(remote,'_installed') as installed:
            with self.assertRaisesRegex(ValueError,'paused'):
                remote.deploy_inputs(config,'TargetA',{})
            installed.assert_not_called()
        with patch.object(remote,'_installed',return_value={'submissions_enabled':False}), \
             patch.object(remote,'reconcile',return_value=[{'status':'cloaking'}]) as reconcile, \
             patch.object(remote,'ssh') as ssh:
            self.assertEqual(remote.tick(config),[{'status':'cloaking'}])
            reconcile.assert_called_once_with(config)
            ssh.assert_not_called()

    def fixture(self, parent, generation='epoch1', target='TargetA'):
        root = Path(parent) / 'reddtea' / 'manager'
        directory = root / 'jobs' / target / generation
        export = root / 'inputs' / target / generation
        epoch = export / 'datafiles' / target / 'AM' / (target + '_gdr4.vot')
        epoch.parent.mkdir(parents=True)
        epoch.write_text('verified raw GDR4 bytes')
        starts = export / 'starting_positions' / (target + '.json')
        starts.parent.mkdir()
        starts.write_text('{}')
        numerical = export / 'inputs/empress-numerical-manifest.json'
        worker.emit(numerical, {})
        analysis = export / 'inputs/empress-analysis.json'
        worker.emit(analysis, dict(status='processed', target=target, numerical_processing_verified=True,
            starts={'sha256':worker.digest(starts)}, numerical_manifest={'sha256':worker.digest(numerical)}))
        manifest = {'schema': 'empress-emperor-export-v1',
                    'numerical_processing_verified':True,
                    'files': {str(epoch.relative_to(export)): worker.digest(epoch),
                              str(starts.relative_to(export)): worker.digest(starts),
                              str(numerical.relative_to(export)): worker.digest(numerical),
                              str(analysis.relative_to(export)): worker.digest(analysis)},
                    'targets': {target: {
                        'am_files': [{'path': str(epoch.relative_to(export)), 'sha256': worker.digest(epoch)}],
                        'starts': {'path': str(starts.relative_to(export)), 'sha256': worker.digest(starts)}}}}
        worker.emit(export / 'manifest.json', manifest)
        job = dict(target=target, generation=generation, status='ready',
                   manifest_sha256=worker.digest(export / 'manifest.json'), epoch_sha256=worker.digest(epoch),
                   export_root=str(export), runtime_root=str(root / 'runtime'),
                   worker=str(root / 'runtime' / 'cloak_worker.py'),
                   job_directory=str(directory), job_name='gm_1234')
        worker.emit(directory / 'job.json', job)
        return root, directory, job

    def five(self, parent, generation='epoch1', prefix='Target'):
        fixtures = [self.fixture(parent, generation, prefix + letter) for letter in 'ABCDE']
        return fixtures[0][0], fixtures

    def complete(self, directory, job):
        report = directory / 'output' / 'execution_report.json'
        worker.emit(report, {'executed':True, 'termination':'queue_exhausted',
                             'runs':[{'status':'inconclusive'}]})
        receipt = {key:job[key] for key in ('target','generation','manifest_sha256','epoch_sha256')}
        receipt.update(report_sha256=worker.digest(report),computational_success=True,mode='GDR4_ONLY')
        worker.emit(directory / 'computational_success.json', receipt)

    def test_inconclusive_science_can_be_computationally_complete(self):
        report = {'executed': True, 'termination': 'queue_exhausted',
                  'runs': [{'status': 'inconclusive', 'evidence': {'converged': False}}]}
        self.assertEqual(worker.computational_result(report), (True, []))
        report['runs'][0].update(status='failed', error='numerical crash')
        self.assertFalse(worker.computational_result(report)[0])
        report['runs'] = []
        self.assertFalse(worker.computational_result(report)[0])

    def test_timeout_submission_is_durable_and_never_retried(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, fixtures = self.five(temporary)
            calls = []

            def runner(command, **kwargs):
                calls.append(command)
                raise subprocess.TimeoutExpired(command, 45)

            config = {'python': '/fake/python', 'concurrency': 2}
            first = worker.tick(root, config, run=runner)
            second = worker.tick(root, config, run=runner)
            self.assertEqual(first[0]['status'], 'submission_unknown')
            self.assertEqual(second[0]['status'], 'submission_unknown')
            self.assertEqual(len(calls), 1)

    def test_active_same_target_generation_is_not_resubmitted(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, fixtures = self.five(temporary)
            calls = []

            def runner(command, **kwargs):
                calls.append(command)
                if command[0].endswith('qstat'):
                    return subprocess.CompletedProcess(command, 0, '    job_state = R\n', '')
                return subprocess.CompletedProcess(command, 0, '1234.sirius\n', '')

            config = {'python': '/fake/python', 'concurrency': 2}
            worker.tick(root, config, run=runner)
            worker.tick(root, config, run=runner)
            self.assertEqual(sum(command[0].endswith('qsub') for command in calls), 1)
            root, _, _ = self.fixture(temporary, generation='epoch2')
            worker.tick(root, config, run=runner)
            self.assertEqual(sum(command[0].endswith('qsub') for command in calls), 1)

    def test_completion_requires_matching_generation_and_report_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, directory, job = self.fixture(temporary)
            report = directory / 'output' / 'execution_report.json'
            worker.emit(report, {'executed': True, 'termination': 'queue_exhausted',
                                 'runs': [{'status': 'inconclusive'}]})
            receipt = {key: job[key] for key in ('target', 'generation', 'manifest_sha256', 'epoch_sha256')}
            receipt.update(report_sha256=worker.digest(report), computational_success=True, mode='GDR4_ONLY')
            worker.emit(directory / 'computational_success.json', receipt)
            result = worker.reconcile_jobs(root)[0]
            self.assertEqual(result['status'], 'cloaked')
            report.write_text('mutated output')
            result = worker.reconcile_jobs(root)[0]
            self.assertEqual(result['status'], 'failed')

    def test_old_receipt_cannot_complete_a_new_generation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, directory, job = self.fixture(temporary)
            report = directory / 'output' / 'execution_report.json'
            worker.emit(report, {'runs': []})
            receipt = {key: job[key] for key in ('target', 'generation', 'manifest_sha256', 'epoch_sha256')}
            receipt.update(generation='other', report_sha256=worker.digest(report),
                           computational_success=True, mode='GDR4_ONLY')
            worker.emit(directory / 'computational_success.json', receipt)
            self.assertEqual(worker.reconcile_jobs(root)[0]['status'], 'failed')

    def test_rejects_missing_epoch_and_escaping_member(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, directory, job = self.fixture(temporary)
            self.assertEqual(worker.verify_export(job['export_root'], 'TargetA')['epoch_sha256'], job['epoch_sha256'])
            with self.assertRaises(ValueError):
                worker.member(Path(job['export_root']), '../secret')
            manifest_path = Path(job['export_root']) / 'manifest.json'
            manifest = json.loads(manifest_path.read_text())
            manifest['targets']['TargetA']['am_files'] = []
            worker.emit(manifest_path, manifest)
            with self.assertRaisesRegex(ValueError, 'No registered GDR4'):
                worker.verify_export(job['export_root'], 'TargetA')

    def test_ssh_disables_forwardings_and_uses_batch_authentication(self):
        with patch.object(remote.subprocess, 'run') as run:
            run.return_value = subprocess.CompletedProcess([], 0, b'{}', b'')
            remote.ssh({'host': 'sirius'}, 'true')
            command = run.call_args.args[0]
            self.assertIn('ClearAllForwardings=yes', command)
            self.assertIn('BatchMode=yes', command)

    def test_embedded_crontab_program_writes_real_newlines(self):
        writes = []

        def command(argv, **kwargs):
            if argv == ['crontab', '-l']:
                return subprocess.CompletedProcess(argv, 0, '0 1 * * * existing\n', '')
            writes.append(kwargs['input'])
            return subprocess.CompletedProcess(argv, 0, '', '')

        def execute(settings, source, arguments, **kwargs):
            stream = io.StringIO()
            with patch.object(sys, 'argv', ['-c', *arguments]), redirect_stdout(stream), patch('subprocess.run', command):
                exec(compile(source, '<embedded-remote>', 'exec'), {})
            return stream.getvalue()

        settings = dict(python='/fake/python', worker='/reddtea/worker.py', work_root='/reddtea/manager')
        with patch.object(remote, '_installed', return_value=settings), patch.object(remote, '_python', side_effect=execute):
            remote.ensure_scheduler({})
        self.assertEqual(len(writes), 1)
        self.assertTrue(writes[0].endswith('\n'))
        self.assertNotIn('\\n', writes[0])
        self.assertEqual(len(writes[0].splitlines()), 2)

    def test_capture_only_pending_inputs_cannot_submit_a_cloak_job(self):
        with tempfile.TemporaryDirectory() as temporary:
            root,directory,job=self.fixture(temporary)
            manifest=Path(job['export_root'])/'manifest.json'
            value=json.loads(manifest.read_text());value.pop('numerical_processing_verified')
            worker.emit(manifest,value)
            job['manifest_sha256']=worker.digest(manifest)
            worker.emit(directory/'job.json',job)
            with patch.object(worker.subprocess,'run') as submit:
                records=worker.tick(root,{'python':'/fake/python'},run=submit)
                submit.assert_not_called()
            self.assertEqual(records[0]['status'],'blocked')
            self.assertEqual(records[0]['blocked_reason'],'current_numerical_empress_analysis_unverified')
            with patch.object(remote,'_installed') as connection:
                with self.assertRaisesRegex(ValueError,'verified EMPRESS numerical'):
                    remote.deploy_inputs({},'TargetA',dict(generation='epoch1',export_root=job['export_root']))
                connection.assert_not_called()

    def test_older_remote_verifier_cannot_create_current_analysis_readiness(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            worker.emit(root/'manifest.json',{'numerical_processing_verified':True})
            manifest=worker.digest(root/'manifest.json')
            settings=dict(work_root='/work/reddtea/manager',python='/python',worker='/worker')
            prepared=dict(generation='generation',export_root=str(root),manifest_sha256=manifest,
                          epoch_sha256='epoch',receipt={'numerical_processing_verified':True})
            with patch.object(remote,'_installed',return_value=settings), \
                 patch.object(remote,'_transfer'), \
                 patch.object(remote,'ssh',return_value=json.dumps({'manifest_sha256':manifest,'epoch_sha256':'epoch'})):
                with self.assertRaisesRegex(ValueError,'runtime cannot attest'):
                    remote.deploy_inputs({},'A',prepared)

    def test_exactly_five_targets_share_one_five_cpu_48gb_request(self):
        with tempfile.TemporaryDirectory() as temporary:
            root,_=self.five(temporary)
            commands=[]
            def run(command,**kwargs):
                commands.append(command)
                return subprocess.CompletedProcess(command,0,
                    '    job_state = R\n' if command[0].endswith('qstat') else '123.sirius\n','')
            records=worker.tick(root,{'python':'/python','concurrency':2},run=run)
            self.assertEqual(len({job['job_id'] for job in records}),1)
            self.assertTrue(all(job['status']=='cloaking' for job in records))
            batches=worker.batch_records(root)
            self.assertEqual(len(batches),1)
            path,batch=batches[0]
            self.assertEqual(len(batch['members']),5)
            self.assertEqual(batch['parallel'],5)
            script=(path.parent/'run.pbs').read_text()
            self.assertIn('#PBS -l select=1:ncpus=5:mem=48gb',script)
            self.assertIn('run-batch --batch',script)
            worker.tick(root,{'python':'/python','concurrency':2},run=run)
            self.assertEqual(sum(cmd[0].endswith('qsub') for cmd in commands),1)
            self.assertEqual(sum(cmd[0].endswith('qstat') for cmd in commands),1)

    def test_waits_for_five_and_leaves_final_short_batch_pending(self):
        with tempfile.TemporaryDirectory() as temporary:
            root,_=self.five(temporary)
            self.fixture(temporary,target='Sixth')
            with patch.object(worker.subprocess,'run',return_value=subprocess.CompletedProcess([],0,'123.sirius\n','')) as run:
                records=worker.tick(root,{'python':'/python','concurrency':2},run=run)
            self.assertEqual(run.call_count,1)
            self.assertEqual(sum(job['status']=='ready' for job in records),1)
            self.assertEqual(sum(job['status']=='cloaking' for job in records),5)
        with tempfile.TemporaryDirectory() as temporary:
            root,_,_=self.fixture(temporary)
            with patch.object(worker.subprocess,'run') as run:
                records=worker.tick(root,{'python':'/python'},run=run)
                run.assert_not_called()
            self.assertEqual(records[0]['status'],'ready')

    def test_two_legacy_singletons_fill_the_two_request_cap_without_mutation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root,_=self.five(temporary)
            legacy=[]
            for index in (1,2):
                _,directory,job=self.fixture(temporary,target='Legacy'+str(index))
                job.update(status='cloaking',job_id=str(index)+'.sirius')
                worker.emit(directory/'job.json',job)
                (directory/'preserved-output').write_bytes(b'existing model output')
                legacy.append((directory,job))
            commands=[]
            def run(command,**kwargs):
                commands.append(command)
                return subprocess.CompletedProcess(command,0,'    job_state = R\n','')
            records=worker.tick(root,{'python':'/python','concurrency':2},run=run)
            self.assertFalse(any(cmd[0].endswith('qsub') for cmd in commands))
            self.assertFalse(worker.batch_records(root))
            self.assertEqual(sum(job['status']=='ready' for job in records),5)
            for directory,job in legacy:
                self.assertEqual((directory/'preserved-output').read_bytes(),b'existing model output')
                self.assertEqual(json.loads((directory/'job.json').read_text())['worker'],job['worker'])
            self.assertEqual(json.loads((root/'last_tick.json').read_text())['active_pbs_requests'],2)

    def test_five_active_member_rows_count_as_one_request_and_keep_all_targets_reserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            root,fixtures=self.five(temporary)
            submissions=[]
            def run(command,**kwargs):
                if command[0].endswith('qstat'):
                    return subprocess.CompletedProcess(command,0,'    job_state = R\n','')
                submissions.append(command)
                return subprocess.CompletedProcess(command,0,str(len(submissions))+'.sirius\n','')
            worker.tick(root,{'python':'/python','concurrency':2},run=run)
            _,directory,job=fixtures[0]
            self.complete(directory,job)
            # This target's first child finished, but its PBS batch still runs.
            self.fixture(temporary,generation='epoch2',target='TargetA')
            for letter in 'ABCD':
                self.fixture(temporary,target='Fresh'+letter)
            records=worker.tick(root,{'python':'/python','concurrency':2},run=run)
            self.assertEqual(len(submissions),1)  # Four eligible distinct targets, not five.
            self.fixture(temporary,target='FreshE')
            records=worker.tick(root,{'python':'/python','concurrency':2},run=run)
            self.assertEqual(len(submissions),2)
            self.assertEqual(len(worker.active_requests(root,records)[0]),2)
            self.assertEqual(next(job for job in records if job['target']=='TargetA' and
                                  job['generation']=='epoch2')['status'],'ready')

    def test_batch_claim_alone_reserves_all_members_after_partial_staging_crash(self):
        with tempfile.TemporaryDirectory() as temporary:
            root,fixtures=self.five(temporary)
            members=[dict(target=job['target'],generation=job['generation'],job=str(directory/'job.json'))
                     for _,directory,job in fixtures]
            worker.emit(root/'batches/claim/batch.json',dict(batch_id='claim',status='submitting',members=members))
            with patch.object(worker.subprocess,'run') as run:
                records=worker.tick(root,{'python':'/python','concurrency':1},run=run)
                run.assert_not_called()
            self.assertTrue(all(job['status']=='ready' for job in records))
            self.assertEqual(len(worker.active_requests(root,records)[0]),1)

    def test_failed_batch_keeps_four_independent_successful_targets_cloaked(self):
        with tempfile.TemporaryDirectory() as temporary:
            root,fixtures=self.five(temporary)
            worker.tick(root,{'python':'/python'},run=lambda command,**kwargs:
                        subprocess.CompletedProcess(command,0,'123.sirius\n',''))
            for _,directory,job in fixtures[:4]:
                self.complete(directory,job)
            worker.emit(fixtures[-1][1]/'failure.json',{'error':'one target failed'})
            calls=[]
            def finished(command,**kwargs):
                calls.append(command)
                return subprocess.CompletedProcess(command,0,'    job_state = F\n    Exit_status = 1\n','')
            records=worker.reconcile_jobs(root,run=finished)
            self.assertEqual(sum(job['status']=='cloaked' for job in records),4)
            self.assertEqual(sum(job['status']=='failed' for job in records),1)
            self.assertEqual(worker.batch_records(root)[0][1]['status'],'failed')
            self.assertEqual(len(calls),1)
            self.assertEqual(len(worker.active_requests(root,records)[0]),0)

    def test_batch_runs_five_isolated_children_and_never_repeats_dispatched_outputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root,_=self.five(temporary)
            worker.tick(root,{'python':'/python'},run=lambda command,**kwargs:
                        subprocess.CompletedProcess(command,0,'123.sirius\n',''))
            path,batch=worker.batch_records(root)[0]
            barrier=threading.Barrier(5)
            calls=[]
            lock=threading.Lock()
            def child(command,**kwargs):
                job_path=Path(command[-1]);job=json.loads(job_path.read_text())
                with lock:
                    calls.append(command)
                self.assertEqual(kwargs['cwd'],job_path.parent)
                self.assertEqual(kwargs['env']['PYTHONPATH'],str(Path(job['runtime_root'])/'src'))
                self.assertEqual(kwargs['env']['OPENBLAS_NUM_THREADS'],'1')
                self.assertEqual(command[-4:-2],[job['worker'],'run'])
                barrier.wait(timeout=5)
                if job['target']=='TargetE':
                    return subprocess.CompletedProcess(command,1)
                self.complete(job_path.parent,job)
                return subprocess.CompletedProcess(command,0)
            self.assertEqual(worker.run_batch(path,run=child),1)
            report=json.loads((path.parent/'batch-status.json').read_text())
            self.assertEqual(sum(item['status']=='completed' for item in report['targets'].values()),4)
            self.assertEqual(sum(item['status']=='failed' for item in report['targets'].values()),1)
            self.assertTrue((root/'jobs/TargetE/epoch1/failure.json').is_file())
            with patch.object(worker.subprocess,'run') as again:
                self.assertEqual(worker.run_batch(path,run=again),2)
                again.assert_not_called()
            self.assertEqual(len(calls),5)

    def test_partial_batch_requires_explicit_configuration(self):
        with tempfile.TemporaryDirectory() as temporary:
            root,_,_=self.fixture(temporary)
            self.fixture(temporary,target='TargetB')
            with patch.object(worker.subprocess,'run',return_value=subprocess.CompletedProcess([],0,'123.sirius\n','')) as run:
                records=worker.tick(root,{'python':'/python','allow_partial_batch':True},run=run)
            self.assertEqual(run.call_count,1)
            path,batch=worker.batch_records(root)[0]
            self.assertEqual(len(batch['members']),2)
            self.assertIn('ncpus=2:mem=48gb',(path.parent/'run.pbs').read_text())

    def test_redelivery_after_controller_upgrade_preserves_existing_member_runtime(self):
        with tempfile.TemporaryDirectory() as temporary:
            root,directory,job=self.fixture(temporary)
            job.update(runtime_sha256='old-runtime',remote_verified=True,empress_analysis_verified=True)
            worker.emit(directory/'job.json',job)
            settings=dict(work_root=str(root),python='/python',worker='/reddtea/new/worker.py',
                          runtime_root='/reddtea/new',runtime_sha256='new-runtime')
            prepared=dict(generation=job['generation'],export_root=job['export_root'],
                manifest_sha256=job['manifest_sha256'],epoch_sha256=job['epoch_sha256'],
                receipt={'numerical_processing_verified':True})
            checked=dict(manifest_sha256=job['manifest_sha256'],epoch_sha256=job['epoch_sha256'],
                         numerical_processing_verified=True)
            def execute(settings,source,arguments,*,data=None,**kwargs):
                output=io.StringIO()
                with patch.object(sys,'argv',['-c',*map(str,arguments)]), \
                     patch.object(sys,'stdin',io.StringIO(data.decode())),redirect_stdout(output):
                    exec(compile(source,'<remote-register>','exec'),{})
                return output.getvalue()
            with patch.object(remote,'_installed',return_value=settings),patch.object(remote,'_transfer'), \
                 patch.object(remote,'ssh',return_value=json.dumps(checked)), \
                 patch.object(remote,'_python',side_effect=execute):
                returned=remote.deploy_inputs({},job['target'],prepared)
            self.assertEqual(returned['worker'],job['worker'])
            self.assertEqual(returned['runtime_root'],job['runtime_root'])
            self.assertEqual(returned['runtime_sha256'],'old-runtime')
            self.assertEqual(json.loads((directory/'job.json').read_text()),job)

    def test_accepted_batch_repairs_unclaimed_member_ids_through_scheduler_completion(self):
        with tempfile.TemporaryDirectory() as temporary:
            root,fixtures=self.five(temporary)
            worker.tick(root,{'python':'/python'},run=lambda command,**kwargs:
                        subprocess.CompletedProcess(command,0,'123.sirius\n',''))
            for index,(_,directory,original) in enumerate(fixtures[:2]):
                current=json.loads((directory/'job.json').read_text())
                current.pop('job_id')
                current['status']='ready' if index==0 else 'submitting'
                if index==0:
                    current.pop('batch_id');current.pop('batch_directory')
                worker.emit(directory/'job.json',current)
            self.assertEqual(len(worker.active_requests(root,[job for _,job in worker.job_records(root)])[0]),1)
            calls=[]
            def running(command,**kwargs):
                calls.append(command)
                return subprocess.CompletedProcess(command,0,'    job_state = R\n','')
            records=worker.tick(root,{'python':'/python'},run=running)
            self.assertEqual(len(calls),1)
            self.assertTrue(all(job['job_id']=='123.sirius' and job['status']=='cloaking' for job in records))
            def finished(command,**kwargs):
                calls.append(command)
                return subprocess.CompletedProcess(command,0,'    job_state = F\n    Exit_status = 1\n','')
            records=worker.tick(root,{'python':'/python'},run=finished)
            self.assertEqual(len(calls),2)
            self.assertTrue(all(job['status']=='failed' for job in records))
            self.assertEqual(len(worker.active_requests(root,records)[0]),0)
            self.assertFalse(any(command[0].endswith('qsub') for command in calls))

    def test_malformed_receipt_and_report_shapes_cannot_abort_reconciliation(self):
        for receipt_shape,report_shape in (([],None),(None,None),('normal',[]),
                                            ('normal',None),('normal',{'executed':True,'runs':[None]})):
            with self.subTest(receipt=receipt_shape,report=report_shape),tempfile.TemporaryDirectory() as temporary:
                root,directory,job=self.fixture(temporary)
                self.complete(directory,job)
                marker=directory/'computational_success.json'
                if receipt_shape!='normal':
                    worker.emit(marker,receipt_shape)
                else:
                    report=directory/'output/execution_report.json'
                    worker.emit(report,report_shape)
                    receipt=json.loads(marker.read_text());receipt['report_sha256']=worker.digest(report)
                    worker.emit(marker,receipt)
                self.assertEqual(worker.reconcile_jobs(root)[0]['status'],'failed')

    def test_duplicate_target_invocation_does_not_write_failure_into_live_job(self):
        with tempfile.TemporaryDirectory() as temporary:
            root,directory,job=self.fixture(temporary)
            (directory/'live-output').write_bytes(b'preserved')
            with (directory/'.run.lock').open('a+') as guard:
                fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
                self.assertEqual(worker.run_target(directory/'job.json'),2)
            self.assertFalse((directory/'failure.json').exists())
            self.assertFalse((directory/'output').exists())
            self.assertEqual((directory/'live-output').read_bytes(),b'preserved')

    def test_zero_exit_children_without_receipts_never_complete_a_batch(self):
        with tempfile.TemporaryDirectory() as temporary:
            root,_=self.five(temporary)
            worker.tick(root,{'python':'/python'},run=lambda command,**kwargs:
                        subprocess.CompletedProcess(command,0,'123.sirius\n',''))
            path,_=worker.batch_records(root)[0]
            self.assertEqual(worker.run_batch(path,run=lambda command,**kwargs:
                            subprocess.CompletedProcess(command,0)),1)
            report=json.loads((path.parent/'batch-status.json').read_text())
            self.assertTrue(all(result['status']=='failed' for result in report['targets'].values()))
            self.assertEqual(len(list(root.glob('jobs/*/*/failure.json'))),5)

    def test_batch_child_command_and_environment_work_with_real_local_subprocesses(self):
        with tempfile.TemporaryDirectory() as temporary:
            root,fixtures=self.five(temporary)
            source="""import hashlib,json,os,pathlib,sys
assert sys.argv[1:3]==['run','--job']
path=pathlib.Path(sys.argv[3]);job=json.loads(path.read_text());root=path.parent
assert pathlib.Path.cwd()==root
assert os.environ['OPENBLAS_NUM_THREADS']=='1'
report=root/'output/execution_report.json';report.parent.mkdir()
report.write_text(json.dumps({'executed':True,'termination':'queue_exhausted','runs':[{'status':'inconclusive'}]}))
receipt={key:job[key] for key in ['target','generation','manifest_sha256','epoch_sha256']}
receipt.update(computational_success=True,mode='GDR4_ONLY',report_sha256=hashlib.sha256(report.read_bytes()).hexdigest())
(root/'computational_success.json').write_text(json.dumps(receipt))
print('completed '+job['target'])
"""
            for _,directory,job in fixtures:
                stub=directory/'isolated_child.py';stub.write_text(source)
                job['worker']=str(stub)
                worker.emit(directory/'job.json',job)
            worker.tick(root,{'python':sys.executable},run=lambda command,**kwargs:
                        subprocess.CompletedProcess(command,0,'123.sirius\n',''))
            path,_=worker.batch_records(root)[0]
            self.assertEqual(worker.run_batch(path),0)
            for _,directory,job in fixtures:
                self.assertTrue(worker.verified_success(directory,job))
                self.assertIn('completed '+job['target'],(directory/'pbs.log').read_text())


if __name__ == '__main__':
    unittest.main()
