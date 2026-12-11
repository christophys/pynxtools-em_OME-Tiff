"""Velox EMD metadata are SI (m, rad, s): regression test for the unit mapping, the operating mode, the active
detector and the NXdata axis indices of the Velox parser."""

import numpy as np
import pytest

from pynxtools_em.parsers.rsciio_velox import RsciioVeloxParser

OM = {
    "Core": {"MetadataDefinitionVersion": "7.9", "MetadataSchemaVersion": "v1/2013/07"},
    "Optics": {
        "Defocus": "3.00407e-08",
        "CameraLength": "0.075",
        "BeamConvergence": "0.00133582",
        "ScanRotation": "0.5",
        "OperatingMode": "1",
        "TemOperatingSubMode": "BrightField",
        "AccelerationVoltage": "300000",
    },
    "Scan": {"DwellTime": "2e-06"},
    "Stage": {
        "AlphaTilt": "-2.017e-05",
        "BetaTilt": "0",
        "HolderType": "FEI Double Tilt",
        "Position": {"x": "0.000373032", "y": "1.19861e-05", "z": "-1.88748e-05"},
    },
    "BinaryResult": {"Detector": "BM-Ceta", "DetectorIndex": "0"},
    "Detectors": {
        "Detector-0": {"DetectorType": "ImagingDetector", "ExposureTime": "1"}
    },
}
EV = "/ENTRY[entry1]/measurement/eventID[event1]"


def _parser():
    p = RsciioVeloxParser.__new__(RsciioVeloxParser)
    p.file_path, p.entry_id, p.verbose = "x.emd", 1, False
    p.id_mgn = {"event_id": 1, "event_img": 1, "event_spc": 1, "roi": 1, "eds_img": 1}
    return p


def test_velox_metadata_in_si():
    t = {}
    _parser().process_event_data_em_metadata({"original_metadata": OM}, t)
    ins = f"{EV}/instrument"
    assert t[f"{ins}/optics/defocus"] == pytest.approx(3.00407e-8)
    assert t[f"{ins}/optics/camera_length"] == pytest.approx(0.075)
    assert t[f"{ins}/optics/semi_convergence_angle"] == pytest.approx(1.33582e-3)
    assert t[f"{ins}/optics/rotation"] == pytest.approx(0.5)
    assert t[f"{ins}/ebeam_column/scan_controller/dwell_time"] == pytest.approx(2e-6)
    assert t[f"{ins}/stageID[stage]/tilt1"] == pytest.approx(-2.017e-5)
    assert np.allclose(
        t[f"{ins}/stageID[stage]/position"], [3.73032e-4, 1.19861e-5, -1.88748e-5]
    )
    assert t[f"{ins}/ebeam_column/operation_mode"] == "TEM BrightField"
    d = f"{ins}/detectorID[detector1]"
    assert t[f"{d}/local_name"] == "BM-Ceta" and t[f"{d}/count_time"] == 1.0
    assert t[f"{d}/type"] == "ImagingDetector"


def test_velox_axis_indices_rectangular_image():
    data = np.arange(12, dtype=np.int16).reshape(3, 4)  # 3 rows (j), 4 columns (i)
    obj = {
        "data": data,
        "axes": [
            {
                "name": "y",
                "size": 3,
                "scale": 2e-10,
                "offset": 0.0,
                "units": "m",
                "navigate": False,
            },
            {
                "name": "x",
                "size": 4,
                "scale": 1e-10,
                "offset": 0.0,
                "units": "m",
                "navigate": False,
            },
        ],
        "metadata": {"General": {"title": "BM-Ceta"}},
        "original_metadata": OM,
    }
    t = {}
    _parser().process_event_data_em_data(obj, t)
    g = f"{EV}/imageID[image1]/image_2d"
    assert list(t[f"{g}/@axes"]) == ["axis_j", "axis_i"]
    assert t[f"{g}/@AXISNAME_indices[axis_j_indices]"] == 0
    assert t[f"{g}/@AXISNAME_indices[axis_i_indices]"] == 1
    aj, ai = (
        t[f"{g}/AXISNAME[axis_j]"]["compress"],
        t[f"{g}/AXISNAME[axis_i]"]["compress"],
    )
    assert aj.shape == (3,) and ai.shape == (4,) and aj.dtype == np.float64
    assert t[f"{g}/real"]["compress"].dtype == np.int16
