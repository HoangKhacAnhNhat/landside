from config import settings

def validate_settings():
    g = settings.GEOMETRY
    assert g["flume_length_m"] > 0
    assert g["flume_width_m"] > 0
    assert g["flume_height_m"] > 0
    assert 0 < g["soil_depth_m"] <= g["flume_height_m"]
    assert 0 <= g["slope_angle_deg"] < 90

    theta = settings.INITIAL["moisture_initial_percent"]
    assert 0 <= theta <= 100

    assert settings.RAINFALL["intensity_mm_h"] >= 0
    assert settings.RAINFALL["durations_min"]
    assert all(d > 0 for d in settings.RAINFALL["durations_min"])

    assert settings.SIMULATION["time_step_min"] > 0
    assert settings.SIMULATION["post_rain_duration_min"] >= 0
    assert settings.MOISTURE_MODEL["drainage_time_constant_min"] > 0


    pwp = settings.PORE_PRESSURE_MODEL
    assert pwp["upper_moisture_reference_percent"] > pwp["critical_moisture_percent"]
    assert pwp["moisture_response_time_min"] > 0
    assert pwp["generation_rate_kpa_per_min"] >= 0
    assert pwp["relaxation_rate_per_min"] >= 0
    assert pwp["maximum_pressure_kpa"] > 0
