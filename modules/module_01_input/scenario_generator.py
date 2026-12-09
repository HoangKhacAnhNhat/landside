from config import settings

def generate_scenarios():
    """Tạo ma trận kịch bản: giữ nguyên cường độ, thay đổi thời gian mưa."""
    intensity = float(settings.RAINFALL["intensity_mm_h"])
    scenarios = []

    for duration in settings.RAINFALL["durations_min"]:
        duration = int(duration)
        rainfall_total = intensity * duration / 60.0
        scenarios.append({
            "scenario_id": f"R{intensity:g}_T{duration:02d}",
            "rainfall_intensity_mm_h": intensity,
            "rainfall_duration_min": duration,
            "rainfall_total_mm": rainfall_total,
            "moisture_initial_percent": float(
                settings.INITIAL["moisture_initial_percent"]
            ),
        })

    return scenarios
