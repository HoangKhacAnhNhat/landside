import json
import pandas as pd

from config import settings
from core.paths import MODULE1_OUTPUT_DIR
from core.validation import validate_settings
from modules.module_01_input.scenario_generator import generate_scenarios

def run_module():
    validate_settings()
    scenarios = generate_scenarios()

    scenario_df = pd.DataFrame(scenarios)
    scenario_path = MODULE1_OUTPUT_DIR / "scenarios.csv"
    scenario_df.to_csv(scenario_path, index=False, encoding="utf-8-sig")

    metadata = {
        "project_name": settings.PROJECT_NAME,
        "geometry": settings.GEOMETRY,
        "soil": settings.SOIL,
        "initial": settings.INITIAL,
        "rainfall": settings.RAINFALL,
        "simulation": settings.SIMULATION,
        "moisture_model": settings.MOISTURE_MODEL,
        "scenarios": scenarios,
        "notes": [
            "Các giá trị cấu hình hiện tại là giả định ban đầu.",
            "Cường độ mưa cố định; chỉ thay đổi thời gian mưa.",
            "Không sử dụng rho_d, porosity, c', phi', Ks hoặc tham số cơ học/thủy lực chưa đo.",
        ],
    }
    metadata_path = MODULE1_OUTPUT_DIR / "configuration.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print("\n=== MODULE 1: INPUT & SCENARIOS ===")
    print(scenario_df.to_string(index=False))
    print(f"\nĐã lưu: {scenario_path}")
    print(f"Đã lưu: {metadata_path}")

    return scenarios
