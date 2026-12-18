from dataclasses import dataclass
from functools import lru_cache
import hashlib
import ipaddress
from pathlib import Path
import zipfile
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
SEED = 42
URL_FEATURES = ["url_chars", "host_chars", "path_chars", "query_chars", "digits",
                "punctuation", "subdomains", "https", "ip_host"]
PAGE_FEATURES = ["LineOfCode", "NoOfImage", "NoOfCSS", "NoOfJS", "NoOfSelfRef", "NoOfExternalRef"]
ARCHIVE_SHA = "0a639fd03aea6308c5b1c10c92aa23c2ce1505447a9137271865cd0badc9a59a"
SUFFIX_SHA = "017501d3fa7911c60ac7e0f68df4122b07216c585c15dc30e0f0c74b8d13a2b9"


class DomainRules:
    def __init__(self, path):
        self.exact, self.wildcard, self.exception = set(), set(), set()
        for line in path.read_text(encoding="utf-8").splitlines():
            rule = line.strip().casefold()
            if not rule or rule.startswith("//"):
                continue
            if rule.startswith("!"):
                self.exception.add(rule[1:])
            elif rule.startswith("*."):
                self.wildcard.add(rule[2:])
            else:
                self.exact.add(rule)

    @lru_cache(maxsize=None)
    def identify(self, hostname):
        host = hostname.strip().lower().rstrip(".")
        if not host:
            raise ValueError("Missing host")
        try:
            address = ipaddress.ip_address(host)
            return address.compressed, 0, 1
        except ValueError:
            pass
        try:
            host = host.encode("idna").decode("ascii").encode("ascii").decode("idna").casefold()
        except UnicodeError:
            pass
        labels = host.split(".")
        suffix_size = 1
        for index in range(len(labels)):
            tail = ".".join(labels[index:])
            size = len(labels) - index
            if tail in self.exception:
                suffix_size = size - 1
                break
            if tail in self.exact:
                suffix_size = max(suffix_size, size)
            if index > 0 and tail in self.wildcard:
                suffix_size = max(suffix_size, size + 1)
        start = max(0, len(labels) - suffix_size - 1)
        return ".".join(labels[start:]), start, 0


def address_features(url, rules, fallback_host=""):
    parts = urlsplit(url if "://" in url else "//" + url.lstrip("/"))
    host = parts.hostname or fallback_host
    group, depth, is_ip = rules.identify(host)
    values = (len(url), len(host), len(parts.path), len(parts.query),
              sum(ch.isdigit() for ch in url),
              sum(not ch.isalnum() and not ch.isspace() for ch in url),
              depth, int(parts.scheme.lower() == "https"), is_ip)
    return values, group, int(not parts.hostname)


@dataclass
class Cohort:
    features: pd.DataFrame
    y: np.ndarray
    groups: np.ndarray
    source_rows: np.ndarray
    audit: dict


def load_cohort():
    archive = DATA / "PhiUSIIL_Phishing_URL_Dataset.zip"
    suffix_file = DATA / "public_suffix_list.dat"
    for path, expected in [(archive, ARCHIVE_SHA), (suffix_file, SUFFIX_SHA)]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"File checksum mismatch: {path.name}")
    with zipfile.ZipFile(archive) as zf, zf.open("PhiUSIIL_Phishing_URL_Dataset.csv") as member:
        raw = pd.read_csv(member, usecols=["URL", "Domain", "label", *PAGE_FEATURES],
                          encoding="utf-8-sig", keep_default_na=False)
    if set(raw.label.unique()) != {0, 1} or raw.URL.eq("").any():
        raise ValueError("Unexpected target values or missing URL")
    conflicts = raw.groupby("URL", sort=False).label.nunique().gt(1).sum()
    if conflicts:
        raise ValueError(f"{conflicts} exact URL strings have conflicting labels")
    unique = raw.drop_duplicates("URL", keep="first")
    rules = DomainRules(suffix_file)
    identifiers, rows = [], []
    fallback_count = 0
    for url, domain in zip(unique.URL, unique.Domain):
        values, group, used_fallback = address_features(url, rules, fallback_host=domain)
        fallback_count += used_fallback
        identifiers.append(group)
        rows.append(values)
    features = pd.DataFrame(rows, columns=URL_FEATURES, dtype=np.int32)
    for column in PAGE_FEATURES:
        features[column] = pd.to_numeric(unique[column], errors="raise").to_numpy(dtype=np.int32)
    if features.isna().any().any() or features.lt(0).any().any():
        raise ValueError("Unexpected missing or negative feature")
    groups, names = pd.factorize(np.asarray(identifiers, dtype=object), sort=True)
    sizes = np.bincount(groups)
    audit = dict(raw_rows=len(raw), raw_legitimate=int(raw.label.sum()),
                 raw_phishing=int((raw.label == 0).sum()), exact_copies_removed=len(raw) - len(unique),
                 conflicting_exact_urls=int(conflicts), retained=len(unique), groups=len(names),
                 repeated_groups=int((sizes > 1).sum()), rows_in_repeated_groups=int(sizes[sizes > 1].sum()),
                 host_fallbacks=fallback_count, missing_model_values=int(features.isna().sum().sum()))
    return Cohort(features, (unique.label.to_numpy() == 0).astype(np.int8), groups,
                  unique.index.to_numpy() + 1, audit)


def make_splits(data):
    indices = np.arange(len(data.y))
    source_label = 1 - data.y
    tr, hold = train_test_split(indices, test_size=.30, stratify=source_label, random_state=SEED)
    va, te = train_test_split(hold, test_size=.50, stratify=source_label[hold], random_state=SEED)
    splits = {"random": (tr, va, te)}
    tr, hold = next(GroupShuffleSplit(n_splits=1, test_size=.30, random_state=SEED)
                    .split(indices, groups=data.groups))
    vi, ti = next(GroupShuffleSplit(n_splits=1, test_size=.50, random_state=SEED)
                  .split(hold, groups=data.groups[hold]))
    splits["grouped"] = (tr, hold[vi], hold[ti])
    manifest = pd.DataFrame({"source_row": data.source_rows, "domain_id": data.groups})
    summary = []
    for regime, partitions in splits.items():
        training_domains = set(data.groups[partitions[0]])
        tags = np.empty(len(indices), dtype="U10")
        for name, idx in zip(("train", "validation", "test"), partitions):
            tags[idx] = name
            groups = data.groups[idx]
            summary.append(dict(split=regime, partition=name, urls=len(idx), domains=len(set(groups)),
                                legitimate=int((data.y[idx] == 0).sum()), phishing=int(data.y[idx].sum()),
                                familiar_urls=int(pd.Series(groups).isin(training_domains).sum())))
        manifest[regime] = tags
        if len(np.unique(np.concatenate(partitions))) != len(indices):
            raise ValueError("Incomplete partition")
    tr, va, te = [set(data.groups[idx]) for idx in splits["grouped"]]
    if (tr & va) or (tr & te) or (va & te):
        raise ValueError("A grouped domain crosses partitions")
    return splits, manifest, pd.DataFrame(summary)
