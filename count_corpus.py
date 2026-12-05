# count_corpus.py
# One-time: full CICIoT2023 row counts per class -> corpus_shares.csv
import os
import pandas as pd

ROOT = r"D:\SOFTWARES\LT Fahad MS Thesis data\MS Thesis data\Fahad MS Thesis\Datasets\CICIoT2023 & IoT-DIAD 2024"

TECH_TO_CLASS = {
    # DDoS (12)
    "DDoS-ACK_Fragmentation": "DDoS", "DDoS-HTTP_Flood": "DDoS",
    "DDoS-ICMP_Flood": "DDoS", "DDoS-ICMP_Fragmentation": "DDoS",
    "DDoS-PSHACK_FLOOD": "DDoS", "DDoS-RSTFINFLOOD": "DDoS",
    "DDoS-SYN_Flood": "DDoS", "DDoS-SlowLoris": "DDoS",
    "DDoS-SynonymousIP_Flood": "DDoS", "DDoS-TCP_Flood": "DDoS",
    "DDoS-UDP_Flood": "DDoS", "DDoS-UDP_Fragmentation": "DDoS",
    # DoS (4)
    "DoS-HTTP_Flood": "DoS", "DoS-SYN_Flood": "DoS",
    "DoS-TCP_Flood": "DoS", "DoS-UDP_Flood": "DoS",
    # Mirai (3)
    "Mirai-greeth_flood": "Mirai", "Mirai-greip_flood": "Mirai",
    "Mirai-udpplain": "Mirai",
    # Recon (5)
    "Recon-HostDiscovery": "Recon", "Recon-OSScan": "Recon",
    "Recon-PingSweep": "Recon", "Recon-PortScan": "Recon",
    "VulnerabilityScan": "Recon",
    # Spoofing (2)
    "DNS_Spoofing": "Spoofing", "MITM-ArpSpoofing": "Spoofing",
    # Web-based (6)
    "BrowserHijacking": "Web-based", "Backdoor_Malware": "Web-based",
    "CommandInjection": "Web-based", "SqlInjection": "Web-based",
    "Uploading_Attack": "Web-based", "XSS": "Web-based",
    # BruteForce (1)
    "DictionaryBruteForce": "BruteForce",
    # Benign (1)
    "Benign_Final": "Benign",
}

def count_rows(path):
    """Fast row count: newline count minus header."""
    n = 0
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(1 << 20)
            if not buf:
                break
            n += buf.count(b"\n")
    return max(n - 1, 0)

counts = {}
for tech, cls in TECH_TO_CLASS.items():
    tdir = os.path.join(ROOT, tech)
    for f in os.listdir(tdir):
        if f.endswith(".csv"):
            counts[cls] = counts.get(cls, 0) + count_rows(os.path.join(tdir, f))
    print(f"{tech:28s} -> {cls:10s} running total {counts[cls]}")

total = sum(counts.values())
out = pd.DataFrame([{"label": c, "full_rows": n, "share": n / total}
                    for c, n in counts.items()]).sort_values("share", ascending=False)
out.to_csv("corpus_shares.csv", index=False)
print("\n", out.to_string(index=False))
print("total rows:", total)