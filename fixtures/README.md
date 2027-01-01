# Reference data

Plain files that the tests of each implementation read on their own.

* `cases.json`: 34 small [cases](../spec/case.md) (`input`) with their `stages`: time, steps, state, fractions, balances and leaves after 3 steps. The cases that also have checkpoints add a second stage after 6 steps.
* `checkpoints/<implementation>_<case>.h5`: those cases saved after 3 steps by each implementation. Every implementation must load all of them and reach the second stage.
* `legacy/`: checkpoints written by v1.1 to v2.0. `*_plus3.h5` is the same run three steps later in v2.0.

Tolerances are 1e-11 of the largest value of each component.

## Regenerating

Do this only after an intended numerical change, and review the differences.

```bash
python fixtures/generate.py
```

```matlab
addpath('matlab'); setupTorch;
records = jsondecode(fileread('fixtures/cases.json'));
if isstruct(records), records = num2cell(records); end
for k = 1:numel(records)
    if numel(records{k}.stages) == 2
        c = records{k}.input;
        c.stop_after_steps = 3;
        c.outputs.checkpoint = ['fixtures/checkpoints/matlab_' records{k}.name '.h5'];
        torchRun(c);
    end
end
```

```bash
cd rust && cargo test --test fixtures write_checkpoints -- --ignored
```
