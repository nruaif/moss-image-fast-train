"""
Standalone image, caption, and streaming Danbooru2026 data helpers for moss-image-fast-train.
"""

from __future__ import annotations

import json
import math
import mmap
import os
import random
import re
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image


SHARD_ID_RE = re.compile(r"data-(\d+)")
POST_ID_RE = re.compile(r"(\d+)$")
COUNT_RE = re.compile(r"^([1-6]\+?(girl|boy|other)s?|multiple_(girls|boys|others)|no_humans)$")
KAOMOJI_CHARS = set("^><=;:")
ANIMA_RATING_MAP = {"g": "safe", "s": "sensitive", "q": "nsfw", "e": "explicit"}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# 12 diverse high-score real `nyanko-devs/danbooru2026` prompts (formatted via `format_danbooru_as_anima_prompt`,
# covering solo portraits, 2girls/group scenes, action/skating, painterly style, indoor/outdoor & multi-series).
VAL_PROMPTS = [
    (
        "year 2024, newest, masterpiece, best quality, highres, safe, 1girl, ayase momo, dandadan, spykeee, "
        "bag, blue skirt, bow, brown eyes, brown hair, ceiling light, duffel bag, dutch angle, earrings, indoors, "
        "jewelry, loafers, looking at viewer, loose socks, medium hair, open mouth, pink sweater, red bow, shoes, "
        "skirt, socks, solo, standing, sweater"
    ),
    (
        "year 2024, newest, masterpiece, best quality, highres, safe, 1girl, yat sen (azur lane), "
        "yat sen (paragon of celestial grace) (azur lane), azur lane, black hair, box, chinese clothes, "
        "closed mouth, cloud, cloudy sky, dress, fence, flower, hair flower, hair ornament, hands up, hanfu, "
        "holding, holding box, holding umbrella, light blush, long hair, looking at viewer, oil-paper umbrella, "
        "outdoors, qixiong ruqun, red eyes, sky, solo, thighhighs, umbrella, white dress, white flower"
    ),
    (
        "year 2024, newest, masterpiece, best quality, highres, safe, 1girl, navia (genshin impact), "
        "genshin impact, akramness, bare shoulders, boots, choker, closed eyes, closed mouth, corset, "
        "detached sleeves, dress, drill hair, feet out of frame, fingernails, flower, frilled dress, frills, "
        "from side, garter straps, gun, hat, hat flower, holding, holding gun, holding weapon, jewelry, leaf, "
        "lips, long hair, necklace, profile, rose, sepia, shotgun, sleeves past wrists, smoke, solo, strapless dress"
    ),
    (
        "year 2024, newest, masterpiece, best quality, highres, safe, 1girl, takeba yukari, persona, "
        "persona 3, persona 3 reload, konchi (63438789), apron, arm support, bed, bed sheet, black dress, blush, "
        "brown eyes, brown hair, closed mouth, collared shirt, cowboy shot, desk lamp, dress, earrings, eyelashes, "
        "frilled apron, frilled hairband, frilled thighhighs, frills, hairband, head tilt, indoors, jewelry, "
        "juliet sleeves, lamp, lips, long sleeves, looking at viewer, maid, maid apron, maid headdress, puffy sleeves"
    ),
    (
        "year 2024, newest, masterpiece, best quality, highres, safe, 2girls, multiple girls, kuroki tomoko, "
        "uchi emiri, watashi ga motenai no wa dou kangaetemo omaera ga warui!, hepari, :d, alternate costume, "
        "alternate hairstyle, bags under eyes, black hair, black kimono, blonde hair, blush, braid, "
        "cherry blossoms, crepe, food, green eyes, half updo, holding, holding crepe, holding food, "
        "holding umbrella, japanese clothes, kimono, long hair, long sleeves, looking at another, "
        "oil-paper umbrella, open mouth, petals, pink kimono, profile, short hair, smile, tree, umbrella"
    ),
    (
        "year 2025, newest, masterpiece, best quality, highres, safe, 1girl, kamisaki hikaru, medalist (manga), "
        "alohayuja, black dress, black gloves, black hair, dress, elbow gloves, figure skating, gloves, "
        "ice skates, ice skating, long hair, looking at viewer, outstretched arms, ponytail, skates, skating, "
        "skating rink, sleeveless, sleeveless dress, solo, spotlight, spread arms, yellow eyes"
    ),
    (
        "year 2025, newest, masterpiece, best quality, highres, safe, 1girl, hina (blue archive), "
        "hina (dress) (blue archive), blue archive, keke (user djyu7823), black halo, bouquet, demon girl, "
        "demon horns, demon wings, earrings, halo, holding, holding bouquet, horns, indoors, jewelry, "
        "long hair, looking at viewer, night, purple eyes, solo, standing, white hair, wings"
    ),
    (
        "year 2024, newest, masterpiece, best quality, highres, safe, 1girl, souryuu asuka langley, "
        "neon genesis evangelion, yuta zzyy, bow (music), brown background, closed eyes, closed mouth, "
        "facing viewer, hair between eyes, hair ornament, holding, holding bow (music), holding instrument, "
        "holding violin, impressionism, instrument, interface headset (evangelion), long hair, no lineart, "
        "orange hair, painterly, playing instrument, red ribbon, ribbon, school uniform, solo, two side up, "
        "upper body, violin"
    ),
    (
        "year 2024, newest, masterpiece, best quality, highres, safe, 1girl, makise kurisu, science adventure, "
        "steins;gate, takubon, arm belt, brown jacket, can, collared shirt, dr pepper, drink can, "
        "hair between eyes, jacket, long hair, looking at viewer, mahjong tile, orange hair, parted lips, "
        "poker chip, poker table, shadow, shirt, sidelocks, soda can, solo, table, very long hair, white shirt"
    ),
    (
        "year 2025, newest, masterpiece, best quality, highres, safe, 2girls, multiple girls, "
        "agnes tachyon (umamusume), jungle pocket (umamusume), umamusume, mazu1kan, ahoge, animal ears, "
        "brown hair, brown shoes, closed eyes, closed mouth, coat, computer, crossed bangs, hair ornament, "
        "hairclip, horse ears, horse girl, horse tail, lab coat, laptop, long sleeves, open clothes, open coat, "
        "pleated skirt, purple shirt, red eyes, school uniform, shirt, shoes, sitting, skirt, stairs, tail, thighhighs"
    ),
    (
        "year 2025, newest, masterpiece, best quality, safe, 2girls, multiple girls, fuwawa abyssgard, "
        "fuwawa abyssgard (casual), mococo abyssgard, mococo abyssgard (casual), hololive, hololive english, "
        "stemiomio, :d, animal ear fluff, animal ears, bare shoulders, blonde hair, blue eyes, blue jacket, "
        "blue nails, blue streaks, dog ears, dog girl, dog tail, fang, hair intakes, hair ornament, halterneck, "
        "jacket, long hair, midriff, multicolored hair, nail polish, one eye closed, pink eyes, pink jacket, "
        "siblings, sisters, skirt, smile, streaked hair, tail"
    ),
    (
        "year 2025, newest, masterpiece, best quality, highres, safe, 1boy, 2girls, multiple girls, "
        "beatrice_(re:zero), natsuki subaru, rem_(re:zero), re:zero_kara_hajimeru_isekai_seikatsu, "
        "s (hdru2332), backpack, bag, beret, black hat, black skirt, blonde hair, blush, butterfly-shaped pupils, "
        "buttons, character doll, closed mouth, collared shirt, cowboy shot, doll, drill hair, frilled ribbon, "
        "frills, frown, hair ribbon, hat, holding strap, long hair, looking at viewer, neck ribbon, pantyhose, "
        "parted bangs, pink ribbon, pleated skirt, puffy sleeves, randoseru, red bag, ribbon, shirt"
    ),
]
VAL_NEG_PROMPT = "worst quality, low quality, bad anatomy, old, early, watermark, signature"


# ---------------------------------------------------------------------------
# 1. Image & Danbooru2026 Caption / Index Helpers
# ---------------------------------------------------------------------------
def composite_rgb(img: Image.Image) -> Image.Image:
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[-1])
        return bg
    return img.convert("RGB")


def _clean_tag_anima(tag: str) -> str:
    t = tag.strip().lower()
    return t if any(ch in t for ch in KAOMOJI_CHARS) else t.replace("_", " ")


def format_danbooru_as_anima_prompt(
    char_s: str,
    copy_s: str,
    art_s: str,
    gen_s: str,
    rating: str,
    score: int,
    year: int | None,
    img_w: int = 0,
    img_h: int = 0,
    max_general_tags: int = 40,
) -> str:
    """Format real `nyanko-devs/danbooru2026` metadata in exact Anima prompt tag order."""
    sections: list[str] = []
    if year:
        sections.append(f"year {year}")
        if year >= 2024:
            sections.append("newest")
        elif year >= 2021:
            sections.append("recent")
        elif year >= 2017:
            sections.append("mid")
        elif year >= 2013:
            sections.append("early")
        else:
            sections.append("old")

    if score >= 50:
        sections.extend(["masterpiece", "best quality"])
    elif score >= 15:
        sections.append("best quality")
    elif score >= 5:
        sections.append("good quality")
    elif score <= -5:
        sections.extend(["worst quality", "low quality"])

    if img_w and img_h and (max(img_w, img_h) >= 1600 or (img_w * img_h) >= 1_000_000):
        sections.append("highres")

    rat_tag = ANIMA_RATING_MAP.get((rating or "").lower())
    if rat_tag:
        sections.append(rat_tag)

    counts: list[str] = []
    gens: list[str] = []
    if gen_s:
        for t in gen_s.split():
            if not t:
                continue
            (counts if COUNT_RE.match(t) else gens).append(_clean_tag_anima(t))

    sections.extend(counts)
    if char_s:
        sections.extend(_clean_tag_anima(t) for t in char_s.split() if t)
    if copy_s:
        sections.extend(_clean_tag_anima(t) for t in copy_s.split() if t)
    if art_s:
        sections.extend(_clean_tag_anima(t) for t in art_s.split() if t)
    sections.extend(gens[:max_general_tags])
    return ", ".join(sections)


_META_RECENCY = frozenset({"newest", "recent", "mid", "early", "old"})
_META_QUALITY = frozenset({"masterpiece", "best quality", "good quality", "normal quality", "low quality", "worst quality", "highres"})
_META_RATING = frozenset({"safe", "sensitive", "nsfw", "explicit", "general", "questionable"})

_FAD_CACHE: dict[str, dict] = {}


def load_fad_stats(path: str | Path | None) -> dict | None:
    if not path:
        return None
    key = str(path)
    if key not in _FAD_CACHE:
        p = Path(path)
        if not p.is_file():
            return None
        _FAD_CACHE[key] = torch.load(str(p), map_location="cpu", weights_only=False)
    return _FAD_CACHE[key]


def normalize_anima_caption(
    raw: str,
    tag_shuffle: bool = True,
    tag_dropout: float = 0.1,
    required_tag: str | None = None,
    fad_stats: dict | None = None,
    fad_p_min: float = 0.05,
    fad_p_max: float = 0.78,
    fad_alpha: float = 10.0,
    fad_center: float = 0.35,
    short_prompt_prob: float = 0.15,
) -> str:
    tags = [t.strip() for t in raw.split(",") if t.strip()]
    clean = [t[1:] if t.startswith("@") else t for t in tags]
    if required_tag and required_tag not in clean:
        clean.append(required_tag)

    if fad_stats is None:
        if tag_shuffle and len(clean) > 2:
            head, tail = clean[:2], clean[2:]
            random.shuffle(tail)
            clean = head + tail
        if tag_dropout > 0.0 and len(clean) > 3:
            kept = [t for t in clean if (t == required_tag) or (random.random() > tag_dropout)]
            if kept:
                clean = kept
        return ", ".join(clean)

    # Frequency-Aware Dropout (FAD, arXiv:2603.27199v1) + Category-Aware Metadata Dropout + Short-Prompt Exposure
    char_set = fad_stats["char_tags"]
    artist_set = fad_stats["artist_tags"]
    copy_set = fad_stats["copy_tags"]
    char_cooc = fad_stats["char_cooc"]
    global_freq = fad_stats["global_freq"]

    meta_year, meta_qual, meta_rat = [], [], []
    chars, copies, artists, generals = [], [], [], []
    for t in clean:
        if t.startswith("year ") or t in _META_RECENCY:
            meta_year.append(t)
        elif t in _META_QUALITY:
            meta_qual.append(t)
        elif t in _META_RATING:
            meta_rat.append(t)
        elif t in char_set:
            chars.append(t)
        elif t in copy_set:
            copies.append(t)
        elif t in artist_set:
            artists.append(t)
        else:
            generals.append(t)

    # 1. Whole-group metadata dropout (prevents over-reliance on boilerplate metadata)
    if meta_year and random.random() < 0.25:
        meta_year = []
    if meta_qual and random.random() < 0.15:
        meta_qual = []
    if meta_rat and random.random() < 0.25:
        meta_rat = []
    if copies and random.random() < 0.20:
        copies = []
    if artists and random.random() < 0.25:
        artists = []

    # 2. Protect character triggers (95% keep) so identities bind directly to trigger tags
    if chars:
        kept_chars = [c for c in chars if (c == required_tag) or (random.random() > 0.05)]
        chars = kept_chars if kept_chars else chars[:1]

    # 3. FAD sigmoid dropout on general tags based on max(P(w | char), P_global(w))
    active_coocs = [char_cooc[c] for c in chars if c in char_cooc]
    dp = fad_p_max - fad_p_min
    kept_gen = []
    for w in generals:
        if w == required_tag:
            kept_gen.append(w)
            continue
        r_eff = global_freq.get(w, 0.0)
        for co in active_coocs:
            rc = co.get(w, 0.0)
            if rc > r_eff:
                r_eff = rc
        p_drop = fad_p_min + dp / (1.0 + math.exp(-fad_alpha * (r_eff - fad_center)))
        if random.random() > p_drop:
            kept_gen.append(w)

    # 4. Short-prompt exposure (15%): cap general tags to 2..6 so short user prompts are in-distribution
    if len(kept_gen) > 6 and random.random() < short_prompt_prob:
        random.shuffle(kept_gen)
        kept_gen = kept_gen[: random.randint(2, 6)]
        if required_tag and required_tag not in kept_gen and required_tag not in chars and required_tag not in artists and required_tag not in copies:
            kept_gen.append(required_tag)
    elif tag_shuffle and len(kept_gen) > 1:
        random.shuffle(kept_gen)

    # 5. Order: 50% structured Anima section order, 50% shuffled tail after year/recency
    tail = meta_qual + meta_rat + chars + copies + artists + kept_gen
    if tag_shuffle and len(tail) > 1 and random.random() < 0.5:
        random.shuffle(tail)
    out = meta_year + tail
    return ", ".join(out) if out else ", ".join(clean[:4])


def format_mixed_anima_nl_caption(
    raw_tags: str,
    nl_raw: str | None,
    fad_stats: dict | None = None,
    tag_dropout: float = 0.10,
    short_prompt_prob: float = 0.10,
    nl_hybrid_prob: float = 0.40,
    nl_pure_prob: float = 0.25,
    nl_long_prob: float = 0.70,
    rng: random.Random | None = None,
) -> str:
    """
    Multi-granularity Danbooru2026 + VLM Natural-Language caption mixer:
      - When `nl_raw` ("long\\x1fshort") is present for this post_id:
          * `nl_pure_prob`   (default 25%): pure natural-language caption (`nl_long_prob` long / rest short)
          * `nl_hybrid_prob` (default 40%): Anima trigger header (meta/count/char/copy/artist w/ group dropout) + NL caption
          * remainder        (default 35%): standard FAD-dropped Danbooru tags (with short-prompt exposure)
      - When `nl_raw` is missing: 100% fallback to standard FAD-dropped Danbooru tags.
    """
    r_fn = rng.random if rng is not None else random.random
    if not nl_raw:
        return normalize_anima_caption(
            raw_tags,
            tag_shuffle=True,
            tag_dropout=tag_dropout,
            fad_stats=fad_stats,
            short_prompt_prob=short_prompt_prob,
        )

    parts = nl_raw.split("\x1f", 1)
    long_t = parts[0].strip()
    short_t = parts[1].strip() if len(parts) > 1 else ""
    if not long_t and not short_t:
        return normalize_anima_caption(
            raw_tags,
            tag_shuffle=True,
            tag_dropout=tag_dropout,
            fad_stats=fad_stats,
            short_prompt_prob=short_prompt_prob,
        )

    mode_r = r_fn()
    # 1. Pure Natural Language branch (preserves & sharpens prose-only prompting)
    if mode_r < nl_pure_prob:
        if long_t and short_t:
            return long_t if r_fn() < nl_long_prob else short_t
        return long_t or short_t

    # 2. Hybrid Trigger Header + Natural Language branch (binds char/artist/quality triggers to NL descriptions)
    if mode_r < nl_pure_prob + nl_hybrid_prob:
        nl_txt = (long_t if r_fn() < max(nl_long_prob, 0.80) else short_t) if (long_t and short_t) else (long_t or short_t)
        tags = [t.strip() for t in raw_tags.split(",") if t.strip()]
        clean = [t[1:] if t.startswith("@") else t for t in tags]

        if fad_stats is not None:
            char_set = fad_stats["char_tags"]
            artist_set = fad_stats["artist_tags"]
            copy_set = fad_stats["copy_tags"]
            meta_year, meta_qual, meta_rat = [], [], []
            counts, chars, copies, artists = [], [], [], []
            for t in clean:
                if t.startswith("year ") or t in _META_RECENCY:
                    meta_year.append(t)
                elif t in _META_QUALITY:
                    meta_qual.append(t)
                elif t in _META_RATING:
                    meta_rat.append(t)
                elif COUNT_RE.match(t.replace(" ", "_")):
                    counts.append(t)
                elif t in char_set:
                    chars.append(t)
                elif t in copy_set:
                    copies.append(t)
                elif t in artist_set:
                    artists.append(t)

            if meta_year and r_fn() < 0.25:
                meta_year = []
            if meta_qual and r_fn() < 0.15:
                meta_qual = []
            if meta_rat and r_fn() < 0.25:
                meta_rat = []
            if counts and r_fn() < 0.20:
                counts = []
            if copies and r_fn() < 0.20:
                copies = []
            if artists and r_fn() < 0.25:
                artists = []
            if chars:
                kept_c = [c for c in chars if r_fn() > 0.05]
                chars = kept_c if kept_c else chars[:1]

            header_tags = meta_year + meta_qual + meta_rat + counts + chars + copies + artists
        else:
            header_tags = clean[:6]

        if not header_tags:
            return nl_txt
        header = ", ".join(header_tags)
        return f"{header}. {nl_txt}" if r_fn() < 0.80 else f"{nl_txt}\n{header}"

    # 3. Pure FAD-dropped Danbooru tags branch
    return normalize_anima_caption(
        raw_tags,
        tag_shuffle=True,
        tag_dropout=tag_dropout,
        fad_stats=fad_stats,
        short_prompt_prob=short_prompt_prob,
    )


class CompactDanbooruIndex:
    """Memory-mapped flat binary index mapping Danbooru `post_id -> Anima-formatted caption`."""

    INDEX_VERSION = 1

    def __init__(self, index_dir: Path):
        self.index_dir = Path(index_dir)
        self.ids = np.load(self.index_dir / "ids.npy", mmap_mode="r")
        self.offsets = np.load(self.index_dir / "offsets.npy", mmap_mode="r")
        self._blob_file = open(self.index_dir / "captions.bin", "rb")
        self._blob = mmap.mmap(self._blob_file.fileno(), 0, access=mmap.ACCESS_READ)
        self._n = int(self.ids.shape[0])

    def __len__(self) -> int:
        return self._n

    def get(self, post_id: int) -> str | None:
        if self._n == 0:
            return None
        idx = int(np.searchsorted(self.ids, post_id))
        if idx < self._n and int(self.ids[idx]) == post_id:
            s = int(self.offsets[idx])
            e = int(self.offsets[idx + 1])
            return self._blob[s:e].decode("utf-8")
        return None

    def close(self):
        for attr in ("ids", "offsets"):
            arr = getattr(self, attr, None)
            mm = getattr(arr, "_mmap", None)
            if mm is not None:
                try:
                    mm.close()
                except Exception:
                    pass
        try:
            self._blob.close()
        except Exception:
            pass
        try:
            self._blob_file.close()
        except Exception:
            pass

    @classmethod
    def build_from_pairs(
        cls,
        index_dir: Path,
        pairs: list[tuple[int, str]],
        meta_dict: dict | None = None,
    ) -> "CompactDanbooruIndex":
        index_dir = Path(index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)
        pairs.sort(key=lambda kv: kv[0])
        n = len(pairs)
        ids_arr = np.empty(n, dtype=np.int64)
        off_arr = np.empty(n + 1, dtype=np.uint64)
        blob_tmp = index_dir / "captions.bin.tmp"
        cur = 0
        with open(blob_tmp, "wb") as bf:
            for i, (pid, cap) in enumerate(pairs):
                ids_arr[i] = pid
                off_arr[i] = cur
                b = cap.encode("utf-8")
                bf.write(b)
                cur += len(b)
            off_arr[n] = cur

        ids_tmp = index_dir / "ids.npy.tmp"
        off_tmp = index_dir / "offsets.npy.tmp"
        with open(ids_tmp, "wb") as f:
            np.save(f, ids_arr)
        with open(off_tmp, "wb") as f:
            np.save(f, off_arr)
        os.replace(blob_tmp, index_dir / "captions.bin")
        os.replace(ids_tmp, index_dir / "ids.npy")
        os.replace(off_tmp, index_dir / "offsets.npy")

        meta = dict(meta_dict or {})
        meta["version"] = cls.INDEX_VERSION
        meta["count"] = n
        meta_tmp = index_dir / "index_meta.json.tmp"
        meta_tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        os.replace(meta_tmp, index_dir / "index_meta.json")
        return cls(index_dir)

    @classmethod
    def load_or_build(
        cls,
        index_dir: Path,
        danbooru_repo: str = "nyanko-devs/danbooru2026",
        meta_parquet: str = "",
        rating_filter: str = "",
        min_score: int = -999999,
        min_year: int = 0,
        hf_token: str | None = None,
    ) -> "CompactDanbooruIndex":
        index_dir = Path(index_dir)
        expected_meta = {
            "version": cls.INDEX_VERSION,
            "repo": danbooru_repo,
            "rating_filter": rating_filter,
            "min_score": int(min_score),
            "min_year": int(min_year),
        }
        meta_path = index_dir / "index_meta.json"
        if (
            meta_path.exists()
            and (index_dir / "ids.npy").exists()
            and (index_dir / "offsets.npy").exists()
            and (index_dir / "captions.bin").exists()
        ):
            try:
                saved = json.loads(meta_path.read_text(encoding="utf-8"))
                if all(saved.get(k) == v for k, v in expected_meta.items()):
                    idx = cls(index_dir)
                    print(f"[danbooru] Loaded cached mmap index ({len(idx):,} posts) from {index_dir}", flush=True)
                    return idx
            except Exception:
                pass

        import pyarrow.parquet as pq

        if meta_parquet and Path(meta_parquet).is_file():
            pq_path = meta_parquet
        else:
            print(f"[danbooru] Downloading metadata/posts-snapshot.parquet from {danbooru_repo}...", flush=True)
            pq_path = hf_hub_download(
                repo_id=danbooru_repo,
                filename="metadata/posts-snapshot.parquet",
                repo_type="dataset",
                token=hf_token,
            )

        allowed_ratings = {r.strip().lower() for r in rating_filter.split(",") if r.strip()} if rating_filter else set()
        pf = pq.ParquetFile(pq_path)
        avail = set(pf.schema_arrow.names)
        cols = [
            c for c in (
                "id", "created_at", "rating", "score", "image_width", "image_height",
                "tag_string_artist", "tag_string_character", "tag_string_copyright", "tag_string_general",
            )
            if c in avail
        ]

        t0 = time.time()
        index_dir.mkdir(parents=True, exist_ok=True)
        raw_ids: list[np.ndarray] = []
        raw_lens: list[np.ndarray] = []
        unsorted_blob = index_dir / "captions_unsorted.bin.tmp"

        with open(unsorted_blob, "wb") as bf:
            for rg in tqdm(range(pf.num_row_groups), desc="Indexing Danbooru2026 (Anima format)"):
                tbl = pf.read_row_group(rg, columns=cols)
                ids = tbl["id"].to_pylist()
                n_rg = len(ids)
                ratings = tbl["rating"].to_pylist() if "rating" in avail else [""] * n_rg
                scores = tbl["score"].to_pylist() if "score" in avail else [0] * n_rg
                widths = tbl["image_width"].to_pylist() if "image_width" in avail else [0] * n_rg
                heights = tbl["image_height"].to_pylist() if "image_height" in avail else [0] * n_rg
                arts = tbl["tag_string_artist"].to_pylist() if "tag_string_artist" in avail else [""] * n_rg
                chars = tbl["tag_string_character"].to_pylist() if "tag_string_character" in avail else [""] * n_rg
                copys = tbl["tag_string_copyright"].to_pylist() if "tag_string_copyright" in avail else [""] * n_rg
                gens = tbl["tag_string_general"].to_pylist() if "tag_string_general" in avail else [""] * n_rg
                createds = tbl["created_at"].to_pylist() if "created_at" in avail else [None] * n_rg

                rg_ids: list[int] = []
                rg_lens: list[int] = []
                chunks_b = bytearray()

                for pid, rat, sc, iw, ih, art, ch, cp, gn, cr in zip(
                    ids, ratings, scores, widths, heights, arts, chars, copys, gens, createds
                ):
                    rat_l = (rat or "").lower()
                    if allowed_ratings and rat_l not in allowed_ratings:
                        continue
                    sc_i = int(sc or 0)
                    if min_score > -999999 and sc_i < min_score:
                        continue
                    yr = None
                    if cr is not None:
                        if hasattr(cr, "year"):
                            yr = int(cr.year)
                        else:
                            try:
                                yr = int(str(cr)[:4])
                            except ValueError:
                                yr = None
                    if min_year > 0 and yr is not None and yr < min_year:
                        continue
                    if not (gn or ch or cp):
                        continue
                    cap = format_danbooru_as_anima_prompt(
                        ch or "", cp or "", art or "", gn or "", rat_l, sc_i, yr,
                        img_w=int(iw or 0), img_h=int(ih or 0),
                    )
                    if not cap:
                        continue
                    enc = cap.encode("utf-8")
                    rg_ids.append(int(pid))
                    rg_lens.append(len(enc))
                    chunks_b.extend(enc)

                if rg_ids:
                    bf.write(chunks_b)
                    raw_ids.append(np.asarray(rg_ids, dtype=np.int64))
                    raw_lens.append(np.asarray(rg_lens, dtype=np.uint32))

        if not raw_ids:
            unsorted_blob.unlink(missing_ok=True)
            raise RuntimeError(f"Danbooru2026 index matched 0 posts with filters {expected_meta}!")

        ids_all = np.concatenate(raw_ids)
        lens_all = np.concatenate(raw_lens)
        del raw_ids, raw_lens

        if np.all(ids_all[:-1] <= ids_all[1:]):
            off_arr = np.empty(len(ids_all) + 1, dtype=np.uint64)
            off_arr[0] = 0
            np.cumsum(lens_all, dtype=np.uint64, out=off_arr[1:])
            os.replace(unsorted_blob, index_dir / "captions.bin")
        else:
            src_off = np.empty(len(ids_all) + 1, dtype=np.uint64)
            src_off[0] = 0
            np.cumsum(lens_all, dtype=np.uint64, out=src_off[1:])
            order = np.argsort(ids_all, kind="mergesort")
            ids_all = ids_all[order]
            sorted_lens = lens_all[order]
            off_arr = np.empty(len(ids_all) + 1, dtype=np.uint64)
            off_arr[0] = 0
            np.cumsum(sorted_lens, dtype=np.uint64, out=off_arr[1:])

            blob_tmp = index_dir / "captions.bin.tmp"
            with open(unsorted_blob, "rb") as sf, open(blob_tmp, "wb") as df:
                smm = mmap.mmap(sf.fileno(), 0, access=mmap.ACCESS_READ)
                try:
                    buf = bytearray()
                    for idx_i in order.tolist():
                        buf.extend(smm[int(src_off[idx_i]) : int(src_off[idx_i + 1])])
                        if len(buf) >= 16 * 1024 * 1024:
                            df.write(buf)
                            buf.clear()
                    if buf:
                        df.write(buf)
                finally:
                    smm.close()
            unsorted_blob.unlink(missing_ok=True)
            os.replace(blob_tmp, index_dir / "captions.bin")

        ids_tmp = index_dir / "ids.npy.tmp"
        off_tmp = index_dir / "offsets.npy.tmp"
        with open(ids_tmp, "wb") as f:
            np.save(f, ids_all)
        with open(off_tmp, "wb") as f:
            np.save(f, off_arr)
        os.replace(ids_tmp, index_dir / "ids.npy")
        os.replace(off_tmp, index_dir / "offsets.npy")

        expected_meta["count"] = int(len(ids_all))
        meta_tmp = index_dir / "index_meta.json.tmp"
        meta_tmp.write_text(json.dumps(expected_meta, indent=2), encoding="utf-8")
        os.replace(meta_tmp, meta_path)
        print(f"[danbooru] Built mmap index: {len(ids_all):,} posts in {time.time() - t0:.1f}s -> {index_dir}", flush=True)
        return cls(index_dir)


# ---------------------------------------------------------------------------
# 2. Shard Listing & HDM Shifted Square Crop Helpers
# ---------------------------------------------------------------------------
def extract_shard_id(path_str: str) -> int | None:
    m = SHARD_ID_RE.search(Path(path_str).name)
    return int(m.group(1)) if m else None


def filter_shard_range(paths: list[str], start_shard: int, num_shards: int) -> list[str]:
    end_excl = start_shard + num_shards if num_shards > 0 else 10**9
    selected: list[tuple[int, str]] = []
    for p in paths:
        sid = extract_shard_id(p)
        if sid is not None and start_shard <= sid < end_excl:
            selected.append((sid, p))
    selected.sort(key=lambda kv: kv[0])
    return [p for _, p in selected]


def list_local_tar_shards(local_dir: str | Path, start_shard: int = 0, num_shards: int = 0) -> list[str]:
    root = Path(local_dir)
    if not root.is_dir():
        return []
    tars = sorted(
        str(p) for p in root.rglob("*.tar")
        if p.is_file() and not any(part.startswith(".") for part in p.relative_to(root).parts)
    )
    if not tars:
        return []
    chosen = filter_shard_range(tars, start_shard, num_shards)
    if chosen:
        return chosen
    return tars[start_shard : start_shard + num_shards] if num_shards > 0 else tars


def list_danbooru_shards(
    danbooru_repo: str,
    start_shard: int = 0,
    num_shards: int = 0,
    hf_token: str | None = None,
) -> list[str]:
    api = HfApi(token=hf_token)
    all_files = api.list_repo_files(repo_id=danbooru_repo, repo_type="dataset")
    orig_tars = [f for f in all_files if f.startswith("original/") and f.endswith(".tar")]
    if not orig_tars:
        orig_tars = [f for f in all_files if f.endswith(".tar") and ("data-" in f or "shard" in f)]
    chosen = filter_shard_range(orig_tars, start_shard, num_shards)
    if not chosen and num_shards <= 0:
        chosen = sorted(orig_tars)
    assert chosen, f"No .tar shards found in {danbooru_repo}!"
    return chosen


def list_anima_shards(
    hf_repo: str,
    local_dir: str = "",
    start_shard: int = 120,
    num_shards: int = 80,
    hf_token: str | None = None,
) -> tuple[bool, list[str]]:
    """List Anima-gen paired img+txt `.tar` shards from `local_dir` (if present) or HF `hf_repo`."""
    if local_dir:
        local_tars = list_local_tar_shards(local_dir, start_shard, num_shards)
        if local_tars:
            return True, local_tars
    api = HfApi(token=hf_token)
    all_files = [
        f for f in api.list_repo_files(repo_id=hf_repo, repo_type="dataset")
        if f.endswith(".tar") and ("data-" in f or "shard" in f)
    ]
    chosen = filter_shard_range(all_files, start_shard, num_shards)
    if not chosen and num_shards <= 0:
        chosen = sorted(all_files)
    assert chosen, (
        f"No .tar shards found in {hf_repo} for range [{start_shard:04d}..{start_shard + num_shards - 1:04d}]! "
        f"(Total tar files in repo: {len(all_files)})"
    )
    return False, chosen


def download_tar_xet(hf_repo: str, rel_path: str, hf_token: str | None) -> str:
    return hf_hub_download(repo_id=hf_repo, filename=rel_path, repo_type="dataset", token=hf_token)


def cleanup_cached_tar(local_path: str):
    try:
        p = Path(local_path)
        real_p = p.resolve()
        p.unlink(missing_ok=True)
        if real_p != p and real_p.exists():
            real_p.unlink(missing_ok=True)
    except Exception:
        pass


