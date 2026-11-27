# video_action: does video pretraining reduce the robot demos you need?

A small version of the idea behind video-action robot models (such as Rhoda AI's):
a model pretrained on internet video predicts what should happen next, and an
**inverse dynamics model (IDM)** turns that predicted video into motor commands.

This project builds the IDM half from scratch and asks one question:

> If the IDM's "eyes" were pretrained on video, does it need fewer robot demos to learn?

## The model

```
image now ------> encoder --.
                             +--> MLP --> the 15 actions (0.5 s) that get from "now" to "later"
image 0.5 s later -> encoder -+
joint positions now ---------'
```

Training data comes free from the teleop demos: for any moment in a demo we know the frame then,
the frame half a second later, and exactly which actions you took in between.

## The experiment

Same IDM, same training budget, same held-out demos. Only two things change:

| Encoder | Pretrained on | Trained here? |
|---|---|---|
| `scratch` | nothing | yes |
| `imagenet` | ImageNet still photos (ResNet-18) | yes, gently |
| `vjepa2` | over a million hours of internet video (Meta V-JEPA 2, ViT-L) | no, frozen |

...each trained on 10, 25 and 50 demos = 9 runs. Validation always uses demos 50-54,
which no run trains on. **So record 55 demos.**

The score is the average action error on those held-out demos, compared with a
"don't move" baseline (predict that the arm stays put). Beating the baseline = learned something.

## Files, in the order to read them

1. `config.py`: every setting; runs differ only in `encoder` and `train_episodes`
2. `data.py`: demos -> (frame now, frame later, state) -> actions examples
3. `encoders.py`: the three encoders
4. `model.py`: the IDM
5. `train.py`: training loop, validation, checkpoints
6. `run_study.sh`: all 9 runs; `compare.py`: the chart

## Run it

```
# 1. test the pipeline on fake data (Mac, 3 min)
python make_fake_dataset.py /tmp/fake_ds
python train.py --encoder scratch --train-episodes 6 --val-episodes 6 7 --dataset-dir /tmp/fake_ds --steps 300

# 2. bug check on the real data: loss should fall to ~0
python train.py --encoder imagenet --train-episodes 10 --overfit --steps 500

# 3. the study (GPU machine)
./run_study.sh

# 4. chart (Mac, after copying models/video_action/*/summary.json back)
uv run --no-project --with matplotlib python compare.py
```

## Next steps after the offline study

- **On the arm:** give the IDM a target frame from a held-out demo and execute its actions.
- **Close the loop:** replace the "future frame from a recorded demo" with a frame predicted by a
  video model; that's the full video -> action pipeline.
- **Speed:** cache the frozen V-JEPA 2 features once instead of recomputing them every step.
