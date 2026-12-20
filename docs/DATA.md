# Data

## Format

The dataset is a `metadata.parquet` index, one row per execution with the
single reference of every scenario marked, and Parquet shards of samples with
canonical columns in SI units, partitioned by platform and task, one row group
per execution. `automata_metrics.dataset.Dataset` reads it. Absent sensors are
omitted columns, never zero-filled.

## Sample

[`dataset_sample/`](../dataset_sample) holds 460 executions of 8 of the 45
tasks, enough to run the whole pipeline. Its
[`README.md`](../dataset_sample/README.md) lists all 45 tasks with their
platforms, robots, controllers, scenarios and counts, and documents every
column.

## Full dataset

2,800 executions (131 references, 1,372 successes and 1,297 failures) of 8
real-robot and 37 simulated tasks, 4.8 GB. It is too large for this repository
and will be released separately; its link will be added here.

## Licenses

Code: MIT ([`LICENSE`](../LICENSE)). Data: CC BY 4.0.
