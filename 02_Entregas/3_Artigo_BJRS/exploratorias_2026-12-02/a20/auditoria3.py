import sys, xml.etree.ElementTree as ET, hashlib
B = sys.argv[1]; conf = B + "/03_OpenMC/trabalho/rev00/confirmacao"; camp = B + "/03_OpenMC/trabalho/rev00/campanha"
def ef(path):
    r = ET.parse(path).getroot(); out = []
    for f in r.findall("filter"):
        if f.get("type") == "energyfunction":
            out.append(hashlib.sha256(ET.tostring(f).replace(f'id="{f.get("id")}"'.encode(), b"")).hexdigest()[:12])
    return out
print("energyfunction run_020:", ef(camp + "/run_020/producao/tallies.xml"))
for i in ("1001","1002","1003","1004","1005"):
    print("energyfunction", i, ef(f"{conf}/run_{i}/producao/tallies.xml"))

def resumo_settings(path):
    r = ET.parse(path).getroot()
    out = {}
    for ch in r:
        if ch.tag in ("weight_windows", "mesh"):
            out.setdefault(ch.tag + "_n", 0); out[ch.tag + "_n"] += 1
            if ch.tag == "mesh":
                out["mesh_" + (ch.get("id") or "")] = {c.tag: (c.text or "").strip()[:80] for c in ch}
            else:
                out["ww_attrs"] = {c.tag: (c.text or "").strip()[:60] for c in ch if c.tag not in ("lower_ww_bounds", "upper_ww_bounds")}
                lb = (ch.findtext("lower_ww_bounds") or "").split()
                out["ww_n_bounds"] = len(lb)
        else:
            out[ch.tag] = ET.tostring(ch).decode()[:300]
    return out
a = resumo_settings(f"{conf}/run_1001/producao/settings.xml")
b = resumo_settings(camp + "/run_020/producao/settings.xml")
for k in sorted(set(a) | set(b)):
    va, vb = a.get(k), b.get(k)
    flag = "igual" if va == vb else "DIFERENTE"
    print(f"--- {k}: {flag}")
    if va != vb:
        print("   1001:", va); print("   020 :", vb)
