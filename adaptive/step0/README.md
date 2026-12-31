# Step 0 pilot: one more look before the episode ends

Does it help to hold the first accepted `done` once and ask for one more look, and does the answer differ between the original 4B (`base4b`) and the distilled 4B (`ta4b`)?

One episode gives both results. The default harness ends an episode at the first accepted `done`, so the simulator's verdict at that moment is the default result. The same live episode then goes on with one extra sentence, and its end is the result of the changed harness. Nothing is saved or restored.

| File | Content |
|---|---|
| `confirm.py` | one episode |
| `run_confirm.py`, `lane.sh` | many episodes; servers for one GPU |
| `analyze_confirm.py` | table 0 of the main README |
| `test_confirm.py` | checks without a GPU |

## Rules (written before the first run)

- 35 development tasks, scenes 7-11 (not used by experiments A-C on this server), both planners: 350 episodes. 30 more play a scene a second time to measure chance.
- Success: the planner ended the episode itself and the simulator says that the task is solved. A continuation that breaks off is a failure.
- The sentence is neutral: it names checks that were left out and never says that the task failed. It comes once, and only with 3 or more calls left.
- Read off: direction per planner, saved / broken, share of results that differ. From these, the size of the main run.
- Dynamic rule, a first look at the main question: ask for one more look only if an earlier check that failed or could not be measured was left out. Its result follows exactly from the same episodes (`confirm` where the rule asks, the default elsewhere) and is compared with the better of "never ask" and "always ask" per planner. Other rules tried later on these episodes are exploratory.
- No conclusion about "the best harness differs between models" is drawn from this pilot, whatever it shows.

The two results share all calls up to the first accepted `done`, so an episode that never gets there counts as no difference.
