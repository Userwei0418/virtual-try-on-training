"""Build an offline Studio supplement only from explicit, image-bound human decisions.

The dry run never makes a release. The original studio-146 directory remains read-only.
"""
import argparse
from collections import Counter
from hashlib import sha256 as digest
import json
from pathlib import Path
import shutil
import tarfile
import tempfile

from training.archive import read_lines, sha256, write_json
from training.v71_training_data import (ENDPOINT_FILES, RELEASE_146, RELEASE_LOCK,
                                        RELEASE_RECEIPT, RELEASE_EXCLUSIONS, release_lock)

POOL = Path("artifacts_archive/v71/v71_ext2/flow-expansion-progress")
COLLECTION = POOL / "collection-152-9cbd37e0"
PRIMARY = POOL / "parts-47/recommendation.json"
BASE_LOCK = "7ba4cc4f82f6aa26b67b687a9d291b17d662c6c71845e290a41f4fddea5c571c"
BASE_RECEIPT = "ee96e8cd8ab817c74e0f16c730683c8eb02a6dc8c14efd3a0263731503cd0e54"
SNAPSHOT = "fb829af5cf24a680512c31a62d8e64942da86896ab86596c78779aba3f28d64e"
PREVIOUS = "3867c23587b4abdd8006af60e64c95443566a22bd8bca36217b2e1c510b5db0f"
# Exact ordered-independent (name, aligned image hash) sets from the archived review pages.
REVISIONS = POOL / "review49/revision-index.json"
REVISION_LOCK = "b474d71d4e439eb571502ed30d46f8820928fda697f381a25ff74ffcd3ff1ab4"
EXPORTS = {
    "26834a109133909d264e102732158ca0d6167427dea30c56b4f1043415c8e201":
        "16affc42e0ae472ce066fab4030273a0811c0a8a58f1f97348f1f2b6496e2101",
    "9cbd37e06b63b8fcbbcd50ea56a2bed02f39b39c70dfe0726f76945fb8492ab2":
        "40714deffb8ffdbf67f413d926e4de5b09bd131343bc9f2d6b483cc6c718d137",
    "07047ad787f4c15c106994bc8410911f07b743f47d5c5456778c37d8f7f73cf2":
        "dfef3572f777693f17c9952ed8e6e620730a7b21a17cef3db018418821e554b7",
    "648cac634335a2e3744cdb5cdd085c78deef7dd080bfb68ae9bba1904a428085":
        "b036260308b9d7c4789deead052cf67cfedc98f2c11ef864271ce0d2433ad5b4",
    "4aa9106b8e272805f606c23bc7ed2532c4948199d2afaef2fec3bb21c0c9cc52":
        "64bee402e974d7bb954d1f119e873a9fda5701bc8459f347fbd7e21028da62e5",
    "7e8c3f45da85da038bdbe8c8ef438f58cc6441d68f19c7e724d880f0a170ee28":
        "86d970c2c19664c042d2da95317ae26a64f72434a46457e7bf9fa40f37616c82",
    "667fb4db9fce8ef1c543ab86bae826c78d58bcc13da709ec08f319e42a14d43a":
        "da9d7ea0e28221a909736b0482a9d3f278e9cb1c7d7fe743405384b7ae8d7322",
    SNAPSHOT: "4914a06baabb90a19a7ea595fcaab04bf65e5ecb7be3e47b8cf5a02ac4df8544",
    PREVIOUS: "79896a3e029fdc99461a7bec886aa7d81b8159b5a75f99917899fd67d7ffb8d0",
}
CATALOG = {"pending-signoff.jsonl": SNAPSHOT,
           "audit.json": "fb546e6d480f71bec397c4ea589b588d9f5dc93616e3035c3dfbc9e02c416f32",
           "candidate-readiness.json": "0c22ec5ee9bf429c21559c85f22ec9025c1901ad4fe5dd152adefce39d892622"}
NEW_CATALOG = {
    "pending-signoff.jsonl": "9cbd37e06b63b8fcbbcd50ea56a2bed02f39b39c70dfe0726f76945fb8492ab2",
    "audit.json": "ca1fd966fb34db827c68d2de02d84312b82396bc0ec836f893e53352765695f4",
    "candidate-readiness.json": "07795a5c5800c9045c51f955d14775576adfb6d8291dd2adfb55366cbb727f60"
}
ARCHIVE = "reviewed-endpoints.tar.gz"
RECEIPT = "reviewed-extension.json"


def require(value, message):
    if not value:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_bytes())


def catalog(folder):
    # Select a complete pinned triple. Mixing old and new QC metadata is invalid.
    manifest_hash = sha256(folder / "pending-signoff.jsonl")
    expected_files = CATALOG if manifest_hash == SNAPSHOT else NEW_CATALOG
    for name, expected in expected_files.items():
        require(sha256(folder / name) == expected, f"Candidate snapshot changed: {name}")
    rows = {r["name"]: r for r in read_lines(folder / "pending-signoff.jsonl")}
    audit = {r["name"]: r for r in load(folder / "audit.json")["cases"]}
    checks = {r["name"]: r for r in load(folder / "candidate-readiness.json")["checks"]}
    require(rows.keys() == audit.keys() == checks.keys(), "Incomplete review")
    return rows, audit, checks


def review_catalog(folder):
    """Include pinned repair versions without replacing previously reviewed pixels."""
    rows, audit, checks = catalog(folder)
    index = REVISIONS if folder == COLLECTION else folder / REVISIONS.name
    if folder != COLLECTION and not index.exists():
        return rows, audit, checks
    require(sha256(index) == REVISION_LOCK, "Revision index changed")
    for rev in load(index):
        r = rev["row"]
        n, old = r["name"], rows[r["revision_of"]]
        require(n not in rows and r["sample_id"] == old["sample_id"]
                and r["teacher_sha256"] != old["teacher_sha256"], "Invalid replacement")
        rows[n], audit[n], checks[n] = r, rev["audit"], rev["check"]
    return rows, audit, checks


def decisions(exports, rows):
    votes = {}
    for doc in exports:
        snapshot = doc["manifest_sha256"]
        entries = doc["decisions"]
        keys = sorted((r["name"], r["aligned_sha256"]) for r in entries)
        require(snapshot in EXPORTS and digest(json.dumps(keys).encode()).hexdigest() == EXPORTS[snapshot],
                "Incomplete or altered vote export")
        for item in entries:
            n, vote = item["name"], item["vote"]
            require(n in rows and rows[n]["teacher_sha256"] == item["aligned_sha256"], "Image changed after review")
            require(vote in ("通过", "剔除", "待定"), "Invalid vote")
            if vote != "待定":
                require(votes.setdefault(n, vote) == vote, f"Conflicting votes: {n}")
    selected = sorted(n for n, v in votes.items() if v == "通过")
    identities = {rows[n].get("revision_of", n) for n in selected}
    require(len(identities) == len(selected), "Original and repaired version both selected")
    require(len(selected) >= 54, "Need at least 54 explicit approvals")
    return selected


def inventory(base, source, names):
    require(sha256(base / RELEASE_LOCK) == BASE_LOCK and sha256(base / RELEASE_RECEIPT) == BASE_RECEIPT,
            "Frozen 146-pair release changed")
    original, receipt = release_lock(base)
    rows, audit, checks = review_catalog(source)
    merged = original.copy()
    hashes = {}
    for n in names:
        r, a, q = rows[n], audit[n], checks[n]
        require(n not in RELEASE_EXCLUSIONS and r["split"] == r["v60_role"] == "train"
                and r["supervision"] == "endpoint_rgb" and r["heldout_image_reads"] == 0
                and a["valid"] and r["teacher_sha256"] == a["target_sha256"]
                and q["face_alpha"] == 0 and q["anchor_mean"] <= 4 and q["anchor_max"] <= 6.5
                and .92 <= q["scale"] <= 1.08, f"Invalid QC: {n}")
        require(not any((t["name"] == n or (t["parent_sha256"], t["garment_sha256"]) ==
                        (r["parent_sha256"], r["garment_sha256"])) for t in merged), "Duplicate pair")
        files = {k: a["files"][k] for k in ENDPOINT_FILES}
        hashes.update({f"pairs/{n}/{k}": h for k, h in files.items()})
        merged.append(dict(r, member_prefix=f"pairs/{n}", packaged_files=files))
    return merged, receipt, hashes


def signed_bytes(base, rows):
    suffix = b"".join((json.dumps(dict(r, visual_review_state="approved"), sort_keys=True,
                                    ensure_ascii=False) + "\n").encode() for r in rows[146:])
    return (base / RELEASE_LOCK).read_bytes() + suffix


def verify_extension(folder):
    """Resolve the sibling baseline, signed image hashes and exact supplemental tensor hashes."""
    info = load(folder / RECEIPT)
    base = folder.parent / "studio-146"
    rows, _, _ = review_catalog(folder)
    names = decisions(info["reviews"], rows)
    merged, old, hashes = inventory(base, folder, names)
    lock = folder / "training-manifest-expanded.jsonl"
    require(lock.read_bytes() == signed_bytes(base, merged)
            and sha256(lock) == info["training_manifest_sha256"]
            and info["files"] == hashes and info["heldout_image_reads"] == 0
            and info["archive"] == ARCHIVE and info["baseline"] == BASE_LOCK,
            "Supplement lock mismatch")
    return read_lines(lock), dict(old, archive=ARCHIVE, sha256=info["sha256"], files=hashes,
        baseline_archive=base / old["archive"], baseline_files=old["files"], baseline_hash=old["sha256"],
        training_manifest_sha256=sha256(lock), endpoint_manifest_sha256=sha256(folder / RECEIPT),
        endpoint_file_hashes=old["endpoint_file_hashes"] | hashes, pairs=len(merged),
        approved_extension=old["approved_extension"] + names, bytes=(folder / ARCHIVE).stat().st_size,
        by_supervision=dict(Counter(r["supervision"] for r in merged)))


def build(folder, names, reviews=None):
    """Create only the selected original canvases. Experimental masks never enter this path."""
    rows, old, hashes = inventory(RELEASE_146, COLLECTION, names)
    _, _, checks = review_catalog(COLLECTION)
    from training.curate_sense_batch_v71 import isolation_check
    isolation_check(rows)
    archive = folder / ARCHIVE
    with tarfile.open(archive, "x:gz", compresslevel=1) as out:
        for r in rows[146:]:
            n = r["name"]
            receipt = Path(r["review_receipt"])
            require(sha256(receipt) == checks[n]["receipt_sha256"], "Review receipt changed")
            verdict = load(receipt)
            require(verdict["passed"] and not verdict["rejections"] and
                    verdict["aligned_sha256"] == r["teacher_sha256"], "Failed review")
            for k in ENDPOINT_FILES:
                src = (POOL / "wrist48/canvases" / r["revision_of"] / k if "revision_of" in r
                       else POOL / "candidate-canvases" / n / k)
                member = f"pairs/{n}/{k}"
                require(not src.is_symlink() and sha256(src) == hashes[member], f"Bad canvas: {member}")
                entry = tarfile.TarInfo(member)
                entry.size = src.stat().st_size
                with src.open("rb") as fp:
                    out.addfile(entry, fp)
    if reviews is not None:
        require(names == decisions(reviews, review_catalog(COLLECTION)[0]), "Unapproved selection")
        for key in CATALOG:
            shutil.copyfile(COLLECTION / key, folder / key)
        if any("revision_of" in r for r in rows[146:]):
            shutil.copyfile(REVISIONS, folder / REVISIONS.name)
        lock = folder / "training-manifest-expanded.jsonl"
        lock.write_bytes(signed_bytes(RELEASE_146, rows))
        write_json(folder / RECEIPT, dict(reviews=reviews, files=hashes, archive=ARCHIVE,
                   sha256=sha256(archive), training_manifest_sha256=sha256(lock),
                   heldout_image_reads=0, baseline=BASE_LOCK))
        return verify_extension(folder)
    return rows, dict(old, dry_run=True, endpoint_file_hashes=old["endpoint_file_hashes"] | hashes,
        by_supervision=dict(Counter(r["supervision"] for r in rows)),
        pairs=len(rows), files=hashes, archive=ARCHIVE, sha256=sha256(archive),
        baseline_archive=RELEASE_146 / old["archive"], baseline_files=old["files"], baseline_hash=old["sha256"])


def preflight(folder, staged, rows, receipt):
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    from training.train_studio_v71 import BatchOrder, CanvasDataset, FAST, NATIVE
    from training.v71_training_data import hydrate_canvases
    hydrate_canvases(folder, staged, receipt)
    seen = {}
    for size in (1, 2):
        sampler = BatchOrder(rows, size, receipt["by_supervision"])
        tally = Counter()
        for k in range(len(rows)):
            mode, batch = sampler.microbatch(k)
            require(all(r["supervision"] == mode for r in batch), "Mixed supervision")
            tally.update(r["name"] for r in batch)
        require(len(tally) == len(rows) and set(tally.values()) == {size}, "Sampler coverage")
    for shape in (FAST, NATIVE):
        dataset = CanvasDataset(staged, shape, receipt["endpoint_file_hashes"])
        for r in rows:
            dataset.load(r)
        seen[str(shape)] = len(dataset.checked)
        print(shape, len(dataset.checked), flush=True)
    return dict(loaded=seen, supervision=receipt["by_supervision"], batch_sizes=[1, 2],
                supplement_files=len(receipt["files"]), heldout_image_reads=0, training_started=False)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--dry-run", action="store_true")
    group.add_argument("--review", type=Path, nargs="+")
    args = cli.parse_args()
    reviews = None
    if args.dry_run:
        names = sorted(load(PRIMARY)["proposed"])
        require(len(names) == 54, "Unexpected shortlist")
    else:
        # Do not archive free-text reviewer notes or local filesystem paths.
        reviews = [dict(manifest_sha256=d["manifest_sha256"],
                   decisions=[{k: r[k] for k in ("vote", "name", "aligned_sha256")} for r in d["decisions"]])
                   for d in map(load, args.review)]
        names = decisions(reviews, review_catalog(COLLECTION)[0])
    parent = RELEASE_146.parent
    with tempfile.TemporaryDirectory(dir=parent, prefix=".v71-preflight-") as tmp:
        work = Path(tmp)
        folder = work / "supplement"
        folder.mkdir()
        if reviews is not None:
            (work / "studio-146").symlink_to(RELEASE_146.resolve(), target_is_directory=True)
        rows, receipt = build(folder, names, reviews)
        if args.dry_run:
            try:
                release_lock(folder)
            except FileNotFoundError:
                pass
            else:
                raise ValueError("Unsigned preview was accepted by the release loader")
        result = preflight(folder, work / "staged", rows, receipt)
        if reviews is not None:
            target = parent / ("studio-expanded-" + receipt["training_manifest_sha256"][:12])
            require(not target.exists(), "Already packed")
            write_json(folder / "verified.json", result)
            folder.rename(target)
            print(target)
    if args.dry_run:
        result.update(baseline=BASE_LOCK, selection=sha256(PRIMARY), admitted=0,
                      temporary_files_removed=not work.exists(), unsigned_lock_rejected=True)
        write_json(POOL / "studio-200-unsigned-preflight.json", result)
    print(result)


if __name__ == "__main__":
    main()

_verify_first250=verify_extension
def verify_extension(folder):
    base, rec=_verify_first250(folder)
    lock=folder/'training-manifest-500.jsonl'
    extra=folder/'v72-portable-251-500.tar'
    require(len(base)==250 and sha256(lock)=='ffcd2115a0c43863ace2a495e5770122c1c8a2aeb53270b90b7ac5980804258b' and sha256(extra)=='421f76a5afb4875f246f6be2763944b3d869c9c92861ba545b1b8ad52465aef7','Unverified expansion')
    rows=read_lines(lock)
    require(rows[:250]==base and len(rows)==500 and len({(r['parent_sha256'],r['garment_sha256']) for r in rows})==500,'Base or pair drift')
    for key in ('name','sample_id','teacher_sha256','member_prefix'):
        require(len({r[key] for r in rows})==500,'Duplicate '+key)
    files={}
    for r in rows[250:]:
        require(r['split']==r['v60_role']=='train' and r['visual_review_state']=='approved' and r['supervision']=='endpoint_rgb' and not r['heldout_image_reads'],'Unsigned endpoint')
        require(set(r['packaged_files'])==set(ENDPOINT_FILES),'Incomplete endpoint')
        for f,h in r['packaged_files'].items():
            files[r['member_prefix']+'/'+f]=h
    require(len(files)==2*(500-250) and not files.keys() & rec['endpoint_file_hashes'].keys(),'Member collision')
    rec.update(extra_archive=extra,extra_files=files,extra_hash='421f76a5afb4875f246f6be2763944b3d869c9c92861ba545b1b8ad52465aef7',pairs=500,
        approved_extension=rec['approved_extension']+[r['name'] for r in rows[250:]],
        training_manifest_sha256=sha256(lock),endpoint_manifest_sha256=digest((rec['endpoint_manifest_sha256']+'421f76a5afb4875f246f6be2763944b3d869c9c92861ba545b1b8ad52465aef7').encode()).hexdigest(),
        endpoint_file_hashes=rec['endpoint_file_hashes']|files,by_supervision=dict(Counter(r['supervision'] for r in rows)))
    return rows,rec
