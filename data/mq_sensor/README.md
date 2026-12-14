# MQ-array measurements (REAL DATA ONLY)

This folder is intentionally empty of measurements. **No MQ data were supplied and none are fabricated.**

Expected layout (all files are git-ignored; keep identifiable data off GitHub):

```
data/mq_sensor/
  raw/<session_id>.csv      one file per session, columns = configs/mq_record_schema.json (+ phase)
  sessions.csv              session_id, session_type {subject|blank|reference}, site, operator
  participants.csv          participant_code_pseudonymous, label {0,1}, diagnosis, age, sex, ...
```
Templates: `templates/sessions_template.csv`, `templates/participants_template.csv`.
Schema validation: `scent_of_cancer.mq.collection.validate_session_frame`.
Protocol and sample-size justification: `docs/DATA_COLLECTION_PROTOCOL.md`.
