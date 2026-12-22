> Archived record from before Run 1 finished. The [recovery report](../run-01-evaluation.md) records its verified completion and downloaded files. Use the [agent handoff](../../agent-handoff.md) for the current milestone.

# Kaggle run handoff

Run 1 is a private, server-side Kaggle Save & Run All job. Closing the Mac does not stop this committed run. At the last check Kaggle showed Running at 251.3 seconds. All three base-model final test metrics had printed, supervised adaptation had finished 400 steps, and the output bundle had not yet appeared.

[Kaggle version 1 logs and output](https://www.kaggle.com/code/sumit1703/tinyverse-gpt-tinystories-training?scriptVersionId=382784787)

| Checkpoint | Parameters | Optimizer steps | Held-out bits per byte |
|---|---:|---:|---:|
| Bigram, 50,000 stories | 65,536 | 2,500 | 6.948945 |
| GPT, 5,000 stories | 890,368 | 2,500 | 1.853217 |
| GPT, 50,000 stories | 890,368 | 2,500 | 1.846303 |

The smoke checkpoint resumed successfully from step 10 to 20. The matched-budget comparison uses the same model configuration and test positions. The larger corpus made a small improvement in this one seed. Supervised adaptation used the 50,000-story base, completed 400 steps, and recorded best validation loss of 1.042223 nats under an answer-only objective. This loss is not directly comparable with the base-model test scores. The sampled outputs still show malformed words and broken sentences.

Dataset revision is f54c09fd23315a6f9c86f9dc80f725de7d8f9c64. Kaggle allocated T4 x2 and the code used a single Tesla T4. The lecture files were not modified. No training ran on the Mac.

When work resumes, open the run link first. Confirm Completed and inspect the Output tab. Expected paths under tinyverse-run/runs include gpt-large/best.pt, gpt-small/best.pt, sft/best.pt, metrics.json and sample.txt under each run. If finalization failed, diagnose with these same logs and avoid restarting verified work unnecessarily. Keep resumable last.pt files private. Run the blind comparison described in the README before preferring the adapted model. Reinforcement learning has not been run. The local Streamlit app is prepared, and deployment has not started.
