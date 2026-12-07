"""Run the full pipeline end to end: D1 acquire -> D1 features -> D2 prospectivity -> D3 VOI -> D4 agents.

    python run_pipeline.py            # everything (downloads ~10 MB of satellite data windows)
    python run_pipeline.py --skip-download
"""
import json
import sys

from mn_platform.shared.config import MODELS


def main():
    if "--skip-download" not in sys.argv:
        from mn_platform.d1_data import acquire
        acquire.main()
    from mn_platform.d1_data import features
    features.main()
    from mn_platform.d2_prospectivity import model
    model.main()
    from mn_platform.d3_resources.estimate import drilling_value_of_information
    (MODELS / "drilling_voi.json").write_text(json.dumps(drilling_value_of_information(), indent=2))
    from mn_platform.d4_agents.agents import _targets, run_recommendation
    for tid in list(_targets())[:5]:
        r = run_recommendation(tid)
        print(f"{tid}: {r['action_type']} ({r['uncertainty']['overall_confidence']} confidence)")
    print("\nDone. Start the platform:  uvicorn mn_platform.api:app --port 8000   ->  http://127.0.0.1:8000/")


if __name__ == "__main__":
    main()
