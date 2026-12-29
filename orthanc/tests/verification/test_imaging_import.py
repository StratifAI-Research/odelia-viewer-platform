"""VER-001. Exercise the viewer's Orthanc with synthetic MR images and no site data."""

import io
import shutil
import subprocess
import time
from pathlib import Path

import pytest
import requests
from dicomweb_client.api import DICOMwebClient
from PIL import Image
from pydicom import dcmwrite
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, ImplicitVRLittleEndian, MRImageStorage, generate_uid
from pynetdicom import AE
from pynetdicom.sop_class import Verification

pytestmark = pytest.mark.integration
VIEWER = Path(__file__).resolve().parents[2] / "viewer"


@pytest.fixture(scope="module")
def orthanc(tmp_path_factory):
    """Use the checkout's Dockerfile and configuration, never an existing PACS."""
    runtime = shutil.which("docker") or shutil.which("podman")
    if not runtime:
        pytest.fail("VER-001 requires Docker or Podman for its disposable Orthanc")

    def run(*args):
        return subprocess.check_output([runtime, *args], text=True, timeout=300).strip()

    image = tmp_path_factory.mktemp("orthanc") / "image-id"
    run("build", "--iidfile", str(image), str(VIEWER))
    container = run(
        "run",
        "--detach",
        "--rm",
        "-p",
        "127.0.0.1::8042",
        "-p",
        "127.0.0.1::4242",
        "-v",
        f"{VIEWER / 'orthanc.json'}:/etc/orthanc/orthanc.json:ro",
        "-e",
        "ORTHANC__PYTHON_SCRIPT=/python/router.py",
        "-e",
        "ORTHANC__NAME=orthanc-viewer",
        image.read_text().strip(),
    )
    try:
        url = "http://" + run("port", container, "8042/tcp")
        port = int(run("port", container, "4242/tcp").split(":")[-1])
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            try:
                if requests.get(f"{url}/feedback/health", timeout=1).status_code == 200:
                    break
            except requests.RequestException:
                pass
            time.sleep(0.2)
        else:
            pytest.fail(f"Viewer Orthanc did not start: {run('logs', container)}")
        yield url, port
    finally:
        run("rm", "--force", container)


def mr_series(syntax):
    """Two distinct slices in one study and series, unique to each import."""
    study, series = generate_uid(), generate_uid()
    images = []
    for i in (1, 2):
        ds = Dataset()
        ds.file_meta = FileMetaDataset()
        ds.file_meta.TransferSyntaxUID = syntax
        ds.SOPClassUID = MRImageStorage
        ds.SOPInstanceUID = generate_uid()
        ds.StudyInstanceUID = study
        ds.SeriesInstanceUID = series
        ds.PatientID = "SYNTH-VER-001"
        ds.PatientName = "SYNTH^Import"
        ds.Modality = "MR"
        ds.BodyPartExamined = "BREAST"
        ds.SeriesNumber = 1
        ds.InstanceNumber = i
        ds.ImagePositionPatient = [0, 0, i]
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.PixelSpacing = [1, 1]
        ds.SliceThickness = 1
        ds.Rows = ds.Columns = 2
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 0
        ds.PixelData = bytes([i, 0, 2, 0, 3, 0, 4, i])
        images.append(ds)
    return images


def part10(ds):
    buffer = io.BytesIO()
    dcmwrite(buffer, ds, enforce_file_format=True)
    return buffer.getvalue()


def upload(url, route, data):
    # Send valid and invalid bytes through the same path, without a client-side parser.
    if route == "instances":
        return requests.post(
            f"{url}/instances", data=data, headers={"Content-Type": "application/dicom"}, timeout=10
        )
    assert route == "stow-rs"
    return requests.post(
        f"{url}/dicom-web/studies",
        headers={
            "Content-Type": 'multipart/related; type="application/dicom"; boundary=ver001',
            "Accept": "application/dicom+json",
        },
        data=b"--ver001\r\nContent-Type: application/dicom\r\n\r\n" + data + b"\r\n--ver001--\r\n",
        timeout=10,
    )


def associate(port, syntax):
    ae = AE(ae_title="VER001")
    ae.acse_timeout = ae.dimse_timeout = ae.network_timeout = 10
    ae.add_requested_context(Verification)
    ae.add_requested_context(MRImageStorage, [syntax])
    association = ae.associate("127.0.0.1", port, ae_title="ORTHANC")
    assert association.is_established
    return association


@pytest.mark.verifies("VER-001.1")
@pytest.mark.parametrize("route", ["stow-rs", "instances", "c-store"])
@pytest.mark.parametrize(
    "syntax", [ExplicitVRLittleEndian, ImplicitVRLittleEndian], ids=["explicit", "implicit"]
)
def test_mr_series_can_be_imported_and_retrieved(orthanc, route, syntax):
    url, port = orthanc
    images = mr_series(syntax)
    if route == "c-store":
        association = associate(port, syntax)
        try:
            for ds in images:
                assert association.send_c_store(ds).Status == 0
        finally:
            association.release()
    else:
        for ds in images:
            response = upload(url, route, part10(ds))
            assert response.status_code == 200, response.text
            if route == "stow-rs":
                stored = response.json()["00081199"]["Value"]
                assert [item["00081155"]["Value"][0] for item in stored] == [ds.SOPInstanceUID]
            else:
                assert response.json()["Status"] == "Success"

    # Query and retrieve independently using the original identifiers. A successful
    # acknowledgement alone cannot prove that both distinct slices are available.
    study, series = images[0].StudyInstanceUID, images[0].SeriesInstanceUID
    client = DICOMwebClient(url=f"{url}/dicom-web")
    indexed = client.search_for_instances(study_instance_uid=study, series_instance_uid=series)
    assert sorted(item["00080018"]["Value"][0] for item in indexed) == sorted(
        ds.SOPInstanceUID for ds in images
    )
    retrieved = client.retrieve_series(study_instance_uid=study, series_instance_uid=series)
    assert len(retrieved) == len(images)
    by_uid = {ds.SOPInstanceUID: ds for ds in retrieved}
    for original in images:
        actual = by_uid[original.SOPInstanceUID]
        assert actual.StudyInstanceUID == study
        assert actual.SeriesInstanceUID == series
        assert actual.PatientID == original.PatientID
        assert actual.SOPClassUID == MRImageStorage
        assert actual.Modality == "MR"
        assert actual.PixelData == original.PixelData


def instance_ids(url):
    response = requests.get(f"{url}/instances", timeout=10)
    response.raise_for_status()
    return set(response.json())


@pytest.mark.verifies("VER-001.2")
@pytest.mark.parametrize("route", ["stow-rs", "instances"])
def test_png_sent_as_dicom_is_rejected_without_storage(orthanc, route):
    url, _ = orthanc
    png = io.BytesIO()
    Image.new("L", (2, 2)).save(png, format="PNG")
    before = instance_ids(url)
    response = upload(url, route, png.getvalue())
    assert response.status_code == 400, response.text
    assert instance_ids(url) == before


@pytest.mark.verifies("VER-001.3")
def test_unrecognized_transfer_syntax_is_not_negotiated(orthanc):
    _, port = orthanc
    # A private syntax unknown to the receiver. C-ECHO on the same association
    # distinguishes a refused presentation context from a connection failure.
    association = associate(port, generate_uid())
    try:
        assert association.send_c_echo().Status == 0
        assert [cx.abstract_syntax for cx in association.rejected_contexts] == [MRImageStorage]
        assert all(cx.abstract_syntax != MRImageStorage for cx in association.accepted_contexts)
    finally:
        association.release()
