# Guardian

Wrist-worn band that estimates emergency risk for older adults living alone.
The band senses and sends; everything below runs on the paired laptop.

## Layout

| Folder | What is in it | Owner |
|---|---|---|
| `contract.py` | the interface every stream follows | |
| `data/` | dataset loaders (UMAFall, FallAllD, WEDA-FALL); `data/raw/` is not in git | Pranavah |
| `core/names.py` | module names used on slides and screens (stored keys unchanged) | |
| `streams/activity/` | Activity Recognition Module (activity_v1, 4 classes, random forest); `stream.py` is the contract wrapper. Model in use `models/activity_rf_even.joblib` (retrained on our timing); his original is `models/activity_rf.joblib` | Sudharshan |
| `streams/motion.py` | Impact and Immobility Detection Module (impact gate, impact score, stillness) | Pranavah |
| `streams/physiological/` | Heart Rate Monitoring Module (PPG -> HR, HRV, XGBoost heart-rate band); `stream.py` is the contract wrapper. Model `models/physiological_xgb.joblib` | Mithuna |
| `streams/archive/` | retired modules (old activity module `context.py`, physiological placeholder) | |
| `core/pipeline.py` | runs every stream on each window; new modules plug in here | Pranavah |
| `core/store.py` | saves outputs in Postgres, reads them back as a given user | Pranavah |
| `core/watch.py` | follows live runs as a given user (terminal stand-in for the live screen) | Pranavah |
| `core/fusion.py` | Emergency Risk Estimation Module (fusion, v3 frozen); the Situational Context Module (time of day, walking) is inside it for now | Pranavah |
| `core/alerts.py` | Alert Escalation Module (check-in, alert, caregiver, urgent) | Pranavah |
| `core/baseline.py` | impact-only detector, used only as a comparison | Pranavah |
| `core/FUSION_DESIGN.md` | fusion design: inputs, emergency types, score, alert levels, expected results | Pranavah |
| `simulator/` | SIMULATED scenarios (real WEDA-FALL motion + synthetic heart rate and PPG); `live.py` plays them in real time | Pranavah |
| `backend/db/init/` | database tables, role-based access rules, demo users | Pranavah |
| `frontend/` | web prototype, three roles, placeholder | Sudharshan |
| `models/` | models in use; older ones in `models/archive/` | |
| `simulator/new_scenarios.py` | Phase 2: five new scenarios N1-N5, expected outcomes locked before the first run | Pranavah |
| `simulator/faults.py` | Phase 2: band and BLE faults (packet loss, dropout, IMU/PPG noise, rotation, clock drift) | Pranavah |
| `testing/robustness.py` | Phase 2: updated scenario testing, new scenarios + every scenario under every fault; results in `testing/outputs/phase2/` | Pranavah |
| `testing/` | every experiment: model choice, tuning, cross-dataset tests | Pranavah |
| `testing/outputs/` | results, figures, `motion_module_log.txt`, Excel, `xgboost.txt` | |
| `testing/check_stream.py` | acceptance check a new stream module must pass before Stage 6 | Pranavah |
| `testing/check_activity_inputs.py` | activity model: timing and unit checks on WEDA-FALL and UMAFall | Pranavah |
| `testing/check_physio_inputs.py` | physiological model: heart-rate sweep on synthetic PPG, checks on her training table | Pranavah |
| `testing/data/` | small derived tables kept in git (Mithuna's PPG-DaLiA feature table) | |
| `testing/module_report.py` | one report on every module + the scenario results | Pranavah |
| `testing/tools/` | probes and debugging tools | |
| `testing/old/` | September notes and scratch scripts, kept for reference | |
| `coursework/` | course assignment files that used the project data | |

## Database (Postgres in Docker)

    copy .env.example .env
    docker compose up -d
    pip install "psycopg[binary]"
    py -m core.store --ping

Demo users are simulated. Roles: admin sees everything, a wearer sees only
themselves, a caregiver sees only the wearers linked to them. The database
enforces this itself (row-level security in `02_access.sql`).

## Run (from the repo root)

The activity model was saved with scikit-learn 1.6.1. Other versions load it
with a warning; `pip install scikit-learn==1.6.1` removes it.


    py -m streams.motion --selftest --model models/motion.joblib
    py -m streams.activity.stream    (activity model loads)
    py testing/test_contract.py
    py -m core.pipeline              (which streams load)
    py -m simulator.run all          (replay the simulated scenarios)
    py -m simulator.run all --db     (same, and save the runs in Postgres)
    py -m core.store --check         (what each demo user can see)
    py -m testing.check_stream all   (acceptance check for every stream module)
    py -m testing.check_activity_inputs   (activity: timing + units check)
    py -m testing.check_physio_inputs     (physiological: HR sweep + training-table checks)
    py -m testing.module_report      (module report + scenario overview figure)
    py -m simulator.live hard_fall_long_lie   (real-time replay into the database)
    py -m core.watch --user 5        (watch live runs as Caregiver 1, in a second terminal)
    py -m testing.robustness new     (Phase 2: new scenarios N1-N5)
    py -m testing.robustness faults --procs 4   (Phase 2: robustness study, long run)
    py -m testing.robustness show    (print the saved Phase 2 results)
    py -m testing.stage4 e3          (any experiment: py -m testing.<script> <step>)

The full history of the motion module, with every number and decision, is in
`testing/outputs/motion_module_log.txt`.
