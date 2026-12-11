# Gaia manager

Coordinate the fifteen requested Gaia products for the frozen 4,471-label
ReddSample_v1 roster, file verified downloads in ReddBank/GDR4_epochs, capture
current EMPRESS inputs, and dispatch GDR4_ONLY CLOAK jobs on Sirius with five
epoch-ready systems in each new job request.

The installation's configuration and SQLite state are in
`/Users/reddtea/reddtea/ReddBank/GDR4_epochs/_manager/`. Credentials stay in the
native macOS credential store for ESA and the user-supplied private token file for Gaia@AIP. Remote AIP workers receive the token through SSH stdin and retain it in an owned mode-0600 file; tokens never enter request receipts, assignment JSON, or logs.

Run from this repository:

```sh
python -B -m tools.gaia_manager.manager --config /Users/reddtea/reddtea/ReddBank/GDR4_epochs/_manager/config.json status
python -B -m tools.gaia_manager.manager --config /Users/reddtea/reddtea/ReddBank/GDR4_epochs/_manager/config.json inventory
python -B -m tools.gaia_manager.manager --config /Users/reddtea/reddtea/ReddBank/GDR4_epochs/_manager/config.json cycle
```

`inventory` collects, files and audits downloads. `cycle` also prepares a batch
of eligible EMPRESS inputs, verifies delivery to Sirius, and reconciles CLOAK.
A process lock rejects overlapping cycles. New targets are attempted before
blocked targets; blocked retries rotate by their last attempt time.

`start-downloads` audits central completion, writes disjoint source/product
ownership for local, Sirius and Predator, installs their workers, and starts
the remote services. `install` installs the local launchd jobs and the Sirius
CLOAK service. These commands change operational services; ordinary status and
inventory work does not reinstall scientific runtimes.

## Files and completion

- `MANIFESTO.md`: current product coverage across all 4,471 labels.
- `products_manifest.csv`: one row per target/product with current status,
  retained file path and checksum. Successful empty TAP queries have their own
  state and retained original response evidence.
- `targets_with_GDR4_through_empress_ready.txt` and `.json`: targets whose
  current epoch generation passed EMPRESS preparation and whose immutable
  inputs were delivered and checksum verified on Sirius.
- `targets_cloaking_cloaked.csv`: all target labels, current generation,
  computational state and PBS job identity.
- `_manager/filed/`, `objects/`, `empress/`, and stage receipts: retained native
  files, original ZIPs, catalogue responses, identity/selection evidence,
  immutable exports and operational provenance.

A remote download does not count as filed until its native bytes and evidence
are transferred and verified locally. Corrupt or missing files lose completion
credit. Unresolved source identities remain in the denominator. Candidate USE
acquisition preserves its identity qualification and does not promote a
physical/component association for inference.

Epoch astrometry triggers EMPRESS independently of the other fourteen products.
Preparation still requires the native decoder, accepted target identity,
source-bound coordinate reference, current valid RV selection and actual
GDR4_ONLY consumer loading. A supported older coordinate reference can be used
when a new Gaia catalogue product is pending. Personal Rule out and Remove RV
decisions remain effective.

EMPRESS processing captures current CompositeWorkspace selections and verifies
the complete current numerical input signature, frozen stream requests, result
checksums and saved starting positions. An exactly matching saved numerical
analysis can be reused. Changed or missing analyses enter a separate bounded
blind numerical queue under the original EMPRESS campaign lock; they remain
`processing` until committed and verified. Only then are RV and epoch inputs
serialized and the native GDR4_ONLY export validated. Native RV timestamps
remain unchanged; unresolved original clock provenance remains explicit.

## Services

Setting `sirius.submissions_enabled` to `false` pauses new CLOAK admissions
and submissions. The manager keeps completed EMPRESS exports locally in
`_manager/prepared-for-sirius/` and continues downloads and completion checks.
The CLOAK cron entry is removed, and remote concurrency is set to zero so older
installed workers also cannot submit. Existing PBS jobs and results remain.
Resuming requires an explicit configuration change and controller installation;
routine manager cycles preserve the pause.

The local launchd labels `org.reddtea.gaia-manager` and
`org.reddtea.gaia-download` run at 1,800-second intervals while this Mac is
available. The first collects and files downloads, prepares up to 25 EMPRESS
targets, verifies Sirius delivery, and refreshes the lists. The second runs a
bounded serial download worker. Each worker checks its assignment and protects
its spool with a file lock.

Sirius and Predator have separately marked `*/30` cron entries. Sirius downloads
run as one-CPU PBS jobs; Predator uses a bounded process. Only the manager's own
cron entries are replaced. Download workers run for at most 1,500 seconds per
invocation, prioritize epochs, checkpoint each request, split failed batches,
and retry failures with a cooldown. Private session jars can be refreshed
through `jobs.refresh_sessions(config)`; workers pick up changed jars between
requests.

The independent Sirius CLOAK service lives below
`/mnt/beegfs_data/work/reddtea/experiments/gaia_manager_20261203/`. It submits
PBS requests for five distinct epoch-ready systems, running their isolated
target processes in parallel on five CPUs with a shared 48 GB memory request.
There are at most two active PBS requests by default. The queue waits for five
eligible systems; shorter final batches require explicit configuration.
Existing single-system jobs keep their original inputs and runtime. Each
system has immutable input and runtime pins and its own computational receipt.
One system's failure does not invalidate another system's successful result.
A durable submission claim prevents
duplicate submission after an uncertain qsub result. Such a result stays
unknown for reconciliation.

The `cloaked` state requires an actual successful computational receipt bound
to the exact generation and execution report. PBS disappearance alone is not
success. Scientific inconclusiveness does not prevent computational completion;
a failed sampler or missing report does. Historical generations remain retained
but never supply completion credit to a changed current input.

The installed source runtime includes the current reddemcee beta-zero handling
needed for negative-infinite likelihoods. The historical nine-system experiment
is preserved; its failed production runs and successful smoke run do not count
as completed production in this manager.

## Validation and service control

```sh
python -B -m pytest tests/test_gaia_manager*.py -q
launchctl print gui/$(id -u)/org.reddtea.gaia-manager
launchctl print gui/$(id -u)/org.reddtea.gaia-download
ssh sirius crontab -l
ssh predator crontab -l
```

To stop the local timers, use `launchctl bootout gui/$(id -u)` followed by the
specific plist under `~/Library/LaunchAgents/`. To stop remote scheduling,
remove only the corresponding `# gaia-manager-...` line from that host's
crontab. Existing PBS jobs are independent of cron; cancel a specific job only
after checking its identity and intended scope. Preserve all acquired data,
state databases, outputs and receipts when stopping services.

## Gaia@AIP and provisional acquisition

When configured with `download_provider=gaia_aip`, each owned queue uses AIP TAP
and DR4 Data Delivery with source batches, private origin-restricted token
authentication, and durable UWS request identity. Pending or uncertain requests
resume their original job rather than creating another request. Public official
clock/schema documents, untouched original AIP VOTables, and exact per-source
derivations remain archived. Consumer annotations are explicitly derived; native
measurements, masks and times are preserved and checked with the scientific loader.

Before either epoch request, exact `all_source_flags` rows are checked. Only one
literal Boolean false proves that product unavailable. Nulls, absent rows and
failed queries remain unknown; unavailable records retain the actual flags response
and do not count as downloaded epochs or EMPRESS readiness.

`candidate_acquisition_plan` can point at an immutable supplemental plan or its
hash-pinned live discovery checkpoint. All 243 unresolved labels remain in scope.
Every candidate source keeps its query/coordinate/identifier evidence. One
source/product request can serve several associations without duplicate owners.
Confirmed campaign sources and previously saved DR4 candidates are requested before broad coordinate alternatives; this is acquisition order and never an identity decision. Candidate files are stored under `<target>/candidates/<source_id>/`, and their
separate manifest is `_manager/candidates-243/products_manifest.csv`. Their
scientific identities remain unaccepted until posterior review; the frozen
canonical campaign is unchanged. A 30-minute discovery service resumes outstanding
queries, and each manager cycle admits new candidates to the existing owners.

An optional `_manager/download-priority.json` with schema
`gaia-manager-download-priority-v1`, policy `empress_not_ruled_out_first`, and
`review_root` pointing at EMPRESS's `review_state/data-workspace-v1` places
unmarked targets before targets with Rule out or legacy priority 9. Each normal
assignment refresh reads the current markers. Shared source requests take the
best priority of their associated targets; missing review records have no marker.
Ordering within each tier, product fairness, exclusive ownership, all 4,471
targets and scientific identity gates are preserved. The assignment-only
`jobs.reprioritize_download_assignments(config)` applies this order without
auditing, admitting/revoking requests, reinstalling services or starting workers.
An existing archive request resumes its original IDs before new batches.

The optional Boolean `selected_sources_first` puts all exact selected campaign
source IDs before provisional alternatives, including sources associated with
both kinds of target. EMPRESS marker ordering remains effective within each
tier. This changes acquisition order only; source/product ownership, target
membership, retained requests and scientific review decisions remain intact.
Workers select the source tier before rotating retry counts, so a fresh
provisional source cannot displace a selected source solely because the latter
has been tried before. Four selected-source batches allow one provisional batch
when both remain eligible. Exact in-flight requests always retain their IDs.

An uncertain AIP submission retains its exact request and exclusive IDs in
`provider_deferred`, with a 15-minute recovery check. Unrelated IDs may progress
while those reservations remain held. Recovery uses the existing durable UWS
job cache; it does not clear uncertain state or repeat an uncertain POST.

With `incremental_epoch_filing=true`, the existing 15-minute download watchdog
also files pending selected-source epochs while the main cycle lock is idle.
It collects coherent snapshots, validates only pending epoch pairs, and merges
an epoch-only audit into the complete product inventory. It skips a busy writer
and performs no EMPRESS or CLOAK actions. Hash-closed offline replay spools can
be listed in `retained_replay_spools`. `incremental_filing.run(config,
collect=False)` consumes an already collected snapshot without fetching again.
The main 30-minute timer and its full scientific reconciliation continue; a
full cycle may take longer than its timer interval.

Collectors publish complete immutable proof closures with bounded per-host
transfer time. Native decoder caches bind exact scientific input and decoder
semantics while rehashing all retained evidence; unrelated transport edits do not
force a campaign-wide decode. Explicitly approved historical proofs can migrate
only when the native inputs and actual decoder code are unchanged.

## Download supervision and live reporting

The optional `download_watchdog_interval_seconds: 900` installs a separate
15-minute launchd check. It verifies missing selected source/product pairs
have an exclusive queue owner or retained-data reservation and resumes idle
queues through their existing guarded entrypoints. It never cancels workers,
repeats an uncertain PBS submission, changes priorities, or starts scientific
analysis. An active lock or PBS allocation prevents a duplicate worker.

`python -B -m tools.gaia_manager.download_watchdog --config CONFIG` observes
activity; adding `--ensure` also resumes idle owned queues. The derived
`_manager/download-activity.json` records per-host observation times, sanitized
errors, resume actions and deduplicated main-target counts by product.
`Downloading` means a target is in a fresh, verified live request; queued tasks,
paused workers, backoff and provisional associations do not inflate it.
Unavailable host evidence makes the live count unknown, with a verified
lower bound retained. Active downloads remain included in `Left to download`.

## Saved ReviewID decisions

When `reviewid_decisions` and `reviewid_dataset` are configured, the manager
and an idle-cycle watchdog pin the saved dataset and decisions, then publish
an immutable additive acquisition-plan successor under `_manager/reviewed-campaigns/`.
The original 4,471-label plan remains unchanged. Exact USE choices enter the
main acquisition view; a blank choice with multiple candidates remains
ambiguous, and bright-catalogue identifiers never become main-catalogue IDs.
`identity-sync.json` records selected, multiple-source and ruled-out counts.
Existing candidate files for an exact selected ID are verified and reused in
the main archive. This changes acquisition bindings, not scientific component
or physical-reference admission.

Large shared provenance objects are hashed once per independent audit. Any
changed path/stat/checksum is rechecked; the memo is cleared for each audit.
Catalogue-only identifier UCD annotations can use an explicitly recorded parser
view while the untouched original response, native values and masks remain
archived. Epoch delivery validation retains its strict original parser.
