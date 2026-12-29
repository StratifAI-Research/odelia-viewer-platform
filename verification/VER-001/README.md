# VER-001: Supported imaging import

- **Requirements:** FR-IHV-001, IR-IMG-001, IR-IMG-002, IR-IMG-003
- **Hazards:** HAZ-004

## Acceptance criterion

Supported imaging inputs are successfully received and unsupported configurations
are not treated as valid.

## How the checks prove it

The platform tests build the viewer's Orthanc from this checkout and start it with
its own configuration, empty storage and two temporary ports on localhost. They
use synthetic breast MR slices with distinct instance UIDs and pixel values.
They exercise the [three documented import routes](../../docs/usage/README.md)
at the storage interface.

| Source | Import interface | Transfer syntaxes tested for MR Image Storage |
| --- | --- | --- |
| Viewer upload | DICOMweb STOW-RS | Explicit VR Little Endian, Implicit VR Little Endian |
| Orthanc web upload | REST POST to `/instances` | Explicit VR Little Endian, Implicit VR Little Endian |
| External DICOM sender | C-STORE to `ORTHANC` | Explicit VR Little Endian, Implicit VR Little Endian |

For each combination the test queries the original study and series via QIDO-RS
and retrieves the series via WADO-RS. Both instances must match the source.
The negative cases send a PNG labelled as DICOM and offer an unknown transfer
syntax. A successful C-ECHO on the same association rules out a connection failure.

The viewer checks cover file selection through the upload queue and the handling
of storage responses. They count here once a viewer version containing those
tests is pinned. The platform and viewer tests exercise each side separately.

**Scope of the evidence.** These cases demonstrate interoperability for the
examples above. ICD-EXT-001 still leaves the approved SOP classes, transfer
syntaxes, MRI sequences and source configurations open. Check 6 remains open
until the released configuration has been exercised at each configured storage
location and authorised repository. For each source, record the configuration
and version, the input identifiers, the import result and the retrieved identifiers.
Include an unsupported input and confirm it cannot enter the normal review workflow.

## Checks

### VER-001.1

Orthanc accepts a two-slice MR series over each route and encoding in the table.
Both original SOP Instance UIDs are indexed under the submitted study and series.
Retrieval preserves the patient ID, study, series, SOP class, modality and pixels of
each instance.

**Evidence:**

- [test_mr_series_can_be_imported_and_retrieved](../../orthanc/tests/verification/test_imaging_import.py#L136) in `test_imaging_import.py`

### VER-001.2

Sending a PNG as DICOM via STOW-RS or the Orthanc upload endpoint returns HTTP 400
and leaves the stored instance IDs unchanged.

**Evidence:**

- [test_png_sent_as_dicom_is_rejected_without_storage](../../orthanc/tests/verification/test_imaging_import.py#L188) in `test_imaging_import.py`

### VER-001.3

When a sender proposes only an unknown transfer syntax for MR Image Storage,
Orthanc refuses that storage context while accepting DICOM verification on the
same connection.

**Evidence:**

- [test_unrecognized_transfer_syntax_is_not_negotiated](../../orthanc/tests/verification/test_imaging_import.py#L200) in `test_imaging_import.py`

### VER-001.4

In a mixed upload, the viewer sends both complete MR files, including one without a
filename extension. It skips a NIfTI file renamed to .dcm, a DICOM directory index
and a ZIP archive, and reports an empty file as failed. None of these four files
reaches storage.

**Evidence:**

- no evidence yet

### VER-001.5

If a STOW-RS response reports that the SOP class or transfer syntax is unsupported,
the viewer reports that file as failed and identifies the reason even when the HTTP
request completes successfully.

**Evidence:**

- no evidence yet

### VER-001.6

For each configured storage location and authorised imaging repository, the released
viewer imports the supported breast MRI studies defined by the approved interface
specification and excludes unsupported inputs from normal review.

**Evidence:**

- no evidence yet
