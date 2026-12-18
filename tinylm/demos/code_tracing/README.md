# Code tracing demo

The whole TinyTracer pipeline in seven short scripts: generate small Python programs, record what each line does, train a small
transformer to predict it, and measure how often the prediction is right. It is meant for reading and learning. Each script is
independent of the TinyLM library and has its settings at the top. For an experiment, use TinyLM: see the
[documentation](../../DOCUMENTATION.md#7-creating-a-new-experiment).

Install TinyLM first (`pip install -e "tinylm[all]"` from the root of the repository). The training and the evaluation need one GPU, and take a few minutes.
From this folder:

```bash
cd 1_data_generation
python 1_tinypy_generator_2.0.py       # 10,000 small programs                     -> data/snippets.txt
python 2_tinypy_code_tracer.py         # runs them and records every step          -> data/traced_snippets.txt
python 3_determinism_filtering.py      # removes traces too long for the model     -> data/determinism_filtered_snippets.txt
python 4_data_preparation.py           # splits into 80/10/10% and tokenizes       -> data/train.bin, val.bin, test.txt

cd ../2_model_training
python train.py                        # trains the model                          -> checkpoints/best-model.pth

cd ../3_inference
python eval.py                         # traces 10 test programs                   -> model-eval.log, infers/*.csv
```

`model-eval.log` gives `hard-accuracy`, the share of programs whose whole trace is correct, and `soft-accuracy`, the share where
only the last line is correct. To evaluate more programs, change `examples[:10]` in `eval.py`.
