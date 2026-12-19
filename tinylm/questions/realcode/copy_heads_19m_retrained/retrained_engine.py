"""The original ablation_engine.py, for models that were trained again.

The original engine first compares its results with the published values of the same model, and runs
the control removals and the forced-attention conditions only if they are identical. A model trained
again can never be identical, so the engine would stop after the first conditions. Here the
comparison is still made and saved (`gates` in full-<arm>-<seed>.json, with the differences), but it
does not stop the run. Nothing else changes: the original file is imported, not copied.
"""
import ablation_engine as engine     # found through PYTHONPATH (profile path starcoder_paper_experiments)


def _recorded_only(compare):
    def wrapper(*args):
        result = compare(*args)
        return dict(result, passed=True, identical_to_published_model=result["passed"])
    return wrapper


engine.compare_mean = _recorded_only(engine.compare_mean)
engine.compare_force = _recorded_only(engine.compare_force)

if __name__ == "__main__":
    engine.run(engine.parser().parse_args())
