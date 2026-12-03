import importlib.util
import json
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[3]


def module(path):
    spec = importlib.util.spec_from_file_location("security_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("role", ["viewer", "router"])
def test_routing_policy( role, monkeypatch):
    policy = module(ROOT / "orthanc" / role / "host_allowlist.py")
    monkeypatch.delenv("ROUTER_HOST_ALLOWLIST", raising=False)
    assert policy.host_is_allowed("http://custom-pacs:8042")
    monkeypatch.setenv("ROUTER_HOST_ALLOWLIST", "orthanc-viewer, PACS")
    for target in ["http://orthanc-viewer:8042/dicom-web", "https://pacs:443", "pacs:4242/AET"]:
        assert policy.host_is_allowed(target)
    for target in ["http://evil", "file://pacs/path", "http://user@pacs", "http://pacs:99999", "http://pacs#x", "http://pacs\\evil", "http://pacs evil"]:
        assert not policy.host_is_allowed(target)


def test_realm_preserves_login_sessions_and_optional_otp():
    realm = json.loads((ROOT / "config/ohif-keycloak-realm.json").read_text())
    client = next(c for c in realm["clients"] if c["clientId"] == "ohif_viewer")
    assert client["attributes"]["pkce.code.challenge.method"] == "S256"
    assert client["publicClient"] and client["standardFlowEnabled"]
    assert not any(client[k] for k in ["implicitFlowEnabled", "directAccessGrantsEnabled", "serviceAccountsEnabled"])
    assert [realm[k] for k in ["accessTokenLifespan", "ssoSessionIdleTimeout", "ssoSessionMaxLifespan"]] == [300, 1800, 36000]
    forms = next(f for f in realm["authenticationFlows"] if f["alias"] == "forms")
    assert any(e.get("flowAlias") == "Browser - Conditional OTP" and e["requirement"] == "CONDITIONAL" for e in forms["authenticationExecutions"])
    assert not next(a for a in realm["requiredActions"] if a["alias"] == "CONFIGURE_TOTP")["defaultAction"]


def test_chat_proxy_preserves_public_host_and_port():
    nginx = (ROOT / "config/nginx.conf").read_text()
    chat_route = nginx.split("location /ws/chat/ {", 1)[1].split("}", 1)[0]
    assert "proxy_set_header Host $http_host;" in chat_route


def test_wado_allowlist_reaches_chat_routers_and_model_images():
    import yaml

    services = yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]
    overlay = yaml.safe_load((ROOT / "docker-compose.model-allowlist.yml").read_text())["services"]
    trained = set()
    for name, service in services.items():
        if name == "chat-middleware" or name.startswith(("odelia-classification-", "orthanc-")):
            env = service["environment"]
            if isinstance(env, list):
                env = dict(setting.split("=", 1) for setting in env)
            assert env["ROUTER_HOST_ALLOWLIST"] == "${ROUTER_HOST_ALLOWLIST:-}", name
        if name.startswith("odelia-classification-") and "@sha256:" in service["image"]:
            trained.add(name)
    assert trained and set(overlay) == trained
    for service in overlay.values():
        mounts = [entry.split(":") for entry in service["volumes"]]
        assert {target for _, target, _ in mounts} == {
            "/app/shared/http_urls.py", "/app/shared/wado_retrieval.py",
        }
        for source, target, mode in mounts:
            assert (ROOT / source).is_file()
            assert Path(source).name == Path(target).name
            assert mode == "ro"
