import os
import re
import json
import math
import shutil
import pathlib
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple, Literal, Iterable

import cv2
from PIL import Image
from rapidfuzz import fuzz
import yt_dlp

from dataclasses import dataclass, field
from typing import List, Literal


def slugify(text: str, max_len: int = 60) -> str:
    """
    Make a filesystem-safe short name.
    """
    text = text.strip().lower()
    text = re.sub(r"[^\w\s-]", "", text)
    text = re.sub(r"[\s_-]+", "_", text)
    text = text.strip("_")
    return text[:max_len] if len(text) > max_len else text or "untitled"

def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path



@dataclass
class FrameSampleConfig:
    mode: Literal["every_n_seconds", "fps"] = "every_n_seconds"
    value: float = 2.0  # seconds if every_n_seconds, fps if fps

@dataclass
class JobConfig:
    channel: str
    video_titles: List[str] = None
    video_ids: List[str] = None
    sample: FrameSampleConfig = field(default_factory=FrameSampleConfig)
    out_root: str = "data"
    max_title_match_candidates: int = 200
    title_match_threshold: int = 85




def ytdlp_extract_info(url: str, download: bool = False) -> dict:
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": not download,
        "extract_flat": "in_playlist",  # metadata only for lists
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        return ydl.extract_info(url, download=download)

def get_channel_videos(channel_url: str, limit: int = 200) -> Tuple[str, List[dict]]:
    """
    Returns (channel_name, videos[])
    Each video is a dict with at least: title, url, id
    """
    # Using the channel's /videos tab tends to return a playlist-like listing
    videos_url = channel_url.rstrip("/") + "/videos"
    info = ytdlp_extract_info(videos_url, download=False)

    channel_name = (
        info.get("channel")
        or info.get("uploader")
        or info.get("channel_id")
        or "unknown_channel"
    )

    entries = info.get("entries") or []
    videos = []
    for e in entries[:limit]:
        if not e:
            continue
        title = e.get("title") or ""
        vid_id = e.get("id")
        # Some "flat" entries provide "url" as video id
        video_url = e.get("url")
        if video_url and not video_url.startswith("http"):
            video_url = f"https://www.youtube.com/watch?v={video_url}"
        elif vid_id and not video_url:
            video_url = f"https://www.youtube.com/watch?v={vid_id}"
        videos.append({"title": title, "id": vid_id, "url": video_url})
    return channel_name, videos



def match_titles(requested: List[str], channel_videos: List[dict], threshold: int = 85) -> Dict[str, dict]:
    """
    Returns dict: requested_title -> matched video dict (title,url,id,score)
    """
    out = {}
    for rt in requested:
        best = None
        best_score = -1
        rt_norm = rt.strip().lower()

        for v in channel_videos:
            vt = (v.get("title") or "").strip()
            if not vt:
                continue
            score = fuzz.token_set_ratio(rt_norm, vt.lower())
            if score > best_score:
                best_score = score
                best = v

        if best and best_score >= threshold:
            out[rt] = {**best, "score": best_score}
        else:
            out[rt] = {"title": None, "url": None, "id": None, "score": best_score}
    return out


def match_video_ids(requested: List[str], channel_videos: List[dict]) -> Dict[str, dict]:
    """
    Returns dict: requested_title -> matched video dict (title,url,id,score)
    """
    out = {}
    for rt in requested:

        out[rt] = {"title": None, "url": None, "id": None}
        for v in channel_videos:
            #print("id: ", v["id"])
            #print("url: ", v["url"])

            if v["id"] == rt:
                out[rt] = v

            #elif v["url"] == rt:
                #v["id"] = v["url"]
                #out[rt] = v
    return out





def download_video(video_url: str, tmp_dir: str) -> str:
    """
    Downloads a video and returns the local file path.
    """
    ensure_dir(tmp_dir)
    ydl_opts = {
        "quiet": False,
        "no_warnings": True,
        "outtmpl": os.path.join(tmp_dir, "%(id)s.%(ext)s"),
        # Get the highest quality available (4K, 60fps, VP9/WebM if possible)
        "format": "bestvideo[height<=2160][fps<=60][ext=webm][vcodec^=vp9]+bestaudio[ext=m4a]/bestvideo[height<=2160][fps<=60][ext=mp4][vcodec^=avc1]+bestaudio[ext=m4a]/best",

        # Merge into MKV (best for quality retention)
        "merge_output_format": "mp4",
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        try:
            info = ydl.extract_info(video_url, download=True)

        except:
            return None
        # yt-dlp provides the final filename
        filepath = ydl.prepare_filename(info)
        # If merged, extension may differ; try to locate actual file
        if not os.path.exists(filepath):
            # common merged output name
            base = os.path.splitext(filepath)[0]
            for ext in (".mp4", ".mkv", ".webm"):
                cand = base + ext
                if os.path.exists(cand):
                    filepath = cand
                    break
        return filepath
    





def compute_frame_indices(cap_fps: float, total_frames: int, sample: FrameSampleConfig) -> List[int]:
    if cap_fps <= 0 or total_frames <= 0:
        return []

    if sample.mode == "every_n_seconds":
        step = max(1, int(round(sample.value * cap_fps)))
    elif sample.mode == "fps":
        # desired frames/sec -> interval in frames
        if sample.value <= 0:
            return []
        step = max(1, int(round(cap_fps / sample.value)))
    else:
        raise ValueError(f"Unknown sampling mode: {sample.mode}")

    return list(range(0, total_frames, step))

def extract_frames_to_pil(
    video_path: str,
    out_dir: str,
    sample: FrameSampleConfig,
    max_frames: Optional[int] = None,
) -> List[Image.Image]:
    """
    Extract frames and save them to disk. Also returns PIL Images.
    """
    ensure_dir(out_dir)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    idxs = compute_frame_indices(fps, total_frames, sample)
    if max_frames is not None:
        idxs = idxs[:max_frames]

    pil_frames: List[Image.Image] = []

    for i, frame_idx in enumerate(idxs):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame_bgr = cap.read()
        if not ok:
            continue

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(frame_rgb)
        pil_frames.append(pil_img)

        # filename uses frame index and approx timestamp
        t_sec = frame_idx / fps if fps > 0 else 0
        fname = f"frame_{frame_idx:09d}_t{t_sec:010.3f}s.png"
        pil_img.save(os.path.join(out_dir, fname), format="PNG")

    cap.release()
    return pil_frames




def run_job(cfg: JobConfig) -> Dict[str, dict]:
    channel_name, channel_videos = get_channel_videos(cfg.channel, limit=cfg.max_title_match_candidates)
    channel_slug = slugify(channel_name, max_len=50)

    matches = match_titles(cfg.video_titles, channel_videos, threshold=cfg.title_match_threshold)

    results = {
        "channel_name": channel_name,
        "channel_slug": channel_slug,
        "matches": matches,
        "outputs": {}
    }

    tmp_dir = ensure_dir(os.path.join(cfg.out_root, "_tmp_downloads", channel_slug))

    for requested_title, m in matches.items():
        if not m.get("url"):
            results["outputs"][requested_title] = {"status": "not_found", "detail": m}
            continue

        video_title_actual = m["title"]
        video_slug = slugify(video_title_actual, max_len=60)

        out_dir = ensure_dir(os.path.join(cfg.out_root, channel_slug, video_slug))
        meta_path = os.path.join(out_dir, "meta.json")

        # Download
        local_path = download_video(m["url"], tmp_dir)

        if not local_path:
            continue

        # Extract frames
        pil_frames = extract_frames_to_pil(
            video_path=local_path,
            out_dir=out_dir,
            sample=cfg.sample,
        )

        # Save metadata
        meta = {
            "requested_title": requested_title,
            "matched_title": video_title_actual,
            "match_score": m.get("score"),
            "video_url": m.get("url"),
            "download_path": local_path,
            "output_dir": out_dir,
            "num_frames": len(pil_frames),
            "sample_mode": cfg.sample.mode,
            "sample_value": cfg.sample.value,
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

        results["outputs"][requested_title] = {
            "status": "ok",
            "meta": meta,
            # Warning: returning the PIL frames list for huge videos can use lots of RAM.
            "pil_frames": pil_frames,
        }

    return results




def run_job_with_ids(cfg: JobConfig) -> Dict[str, dict]:
    channel_name, channel_videos = get_channel_videos(cfg.channel, limit=cfg.max_title_match_candidates)
    channel_slug = slugify(channel_name, max_len=50)

    matches = match_video_ids(cfg.video_ids, channel_videos)

    results = {
        "channel_name": channel_name,
        "channel_slug": channel_slug,
        "matches": matches,
        "outputs": {}
    }

    tmp_dir = ensure_dir(os.path.join(cfg.out_root, "_tmp_downloads", channel_slug))

    for requested_id, m in matches.items():
        if not m.get("url"):
            results["outputs"][requested_id] = {"status": "not_found", "detail": m}
            continue

        video_id_actual = m["id"]
        video_slug = slugify(video_id_actual, max_len=60)

        out_dir = ensure_dir(os.path.join(cfg.out_root, channel_slug, video_slug))
        meta_path = os.path.join(out_dir, "meta.json")

        # Download
        local_path = download_video(m["url"], tmp_dir)

        if not local_path:
            continue

        # Extract frames
        pil_frames = extract_frames_to_pil(
            video_path=local_path,
            out_dir=out_dir,
            sample=cfg.sample,
        )

        # Save metadata
        meta = {
            "requested_id": requested_id,
            "matched_id": video_id_actual,
            "video_url": m.get("url"),
            "download_path": local_path,
            "output_dir": out_dir,
            "num_frames": len(pil_frames),
            "sample_mode": cfg.sample.mode,
            "sample_value": cfg.sample.value,
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

        results["outputs"][requested_id] = {
            "status": "ok",
            "meta": meta,
            # Warning: returning the PIL frames list for huge videos can use lots of RAM.
            "pil_frames": pil_frames,
        }

    return results











def filter_video_names_old(cfg: JobConfig, filter_in_list: List[str], filter_out_list: List[str], exceptions):

    def split_by_chars(input_word):
        # Split on separators: whitespace, comma, semicolon, hyphen (ASCII + Unicode dashes),
        # parentheses (), and square brackets [].
        pattern = r"[;,\s\-\u2010\u2011\u2012\u2013\u2014\u2212()\[\]]+"

        parts = re.split(pattern, input_word)
        return parts
    



    def overlaps_with(input_word, input_list, threshold=0.8):
        tokenize = lambda s: set(re.split(r"[;,\s\-\u2010-\u2014\u2212()\[\]]+", s.lower())) - {""}
        input_tokens = tokenize(input_word)

        for item in input_list:
            if not item:
                continue
            item_tokens = tokenize(item)
            if input_tokens and len(input_tokens & item_tokens) / len(input_tokens | item_tokens) >= threshold:
                return True

        return False


    _, channel_videos = get_channel_videos(cfg.channel, limit=cfg.max_title_match_candidates)


    print(f"Filtering {len(channel_videos)} titles")

    filter_out_set = set()


    for title in filter_out_list:
        if isinstance(title, str):
            for title_word in split_by_chars(title):
                filter_out_set.add(title_word.lower())


    filter_in_set = set()

    for title in filter_in_list:
        if isinstance(title, str):
            for title_word in split_by_chars(title):
                filter_in_set.add(title_word.lower())

    print(f"Filter Out List: \n {filter_out_set}")


    exceptions_set = {e.lower() for e in exceptions}
    
    filtered_videos = []

    for row in channel_videos:
        title = row["title"]
        words = split_by_chars(title)

        keep_title = False

        #print(f"Comparing:\n {words}\n {filter_out_set}")
        scenario = 0
        for word in words:
            word = word.lower()

            if (
                len(word) > 1 and
                word not in exceptions_set and
                overlaps_with(word, filter_out_set)
            ):

                scenario = 1
                keep_title = False

                break  

            elif overlaps_with(word, filter_in_set):
                trigger_word = word
                keep_title = True
                
            


        if keep_title:
            print(f"Accepted video: {title}\n {trigger_word} in filter_in_set")
            filtered_videos.append(title)

        elif scenario == 0:
            print(f"Rejected video: {title}\n no words in filter_in_set")


    print(f"Kept {len(filtered_videos)} titles")

    return filtered_videos














def filter_video_names(cfg: JobConfig, filter_in_lists: List[List[str]], filter_out_list: List[str], exceptions):


    min_chars = 4


    def get_filter_set(input_list):
        output_set = set()

        for title in input_list:
            if isinstance(title, str):
                for title_word in split_by_chars(title):
                    output_set.add(title_word.lower())


        return output_set




    def split_by_chars(input_word):
        # Split on separators: whitespace, comma, semicolon, hyphen (ASCII + Unicode dashes),
        # parentheses (), and square brackets [].
        pattern = r"[;,\s\-\u2010\u2011\u2012\u2013\u2014\u2212()\[\]]+"

        parts = re.split(pattern, input_word)
        return parts
    



    def overlaps_with(input_word, input_list, threshold=0.7):
        

        if len(input_word) < min_chars:
            return False
        

        a = input_word.lower()

        for item in input_list:
            if len(item) < min_chars:
                continue
            b = item.lower()

            if a.startswith(b) or b.startswith(a):
                overlap = min(len(a), len(b)) / max(len(a), len(b))
                if overlap >= threshold:
                    return True

        return False


    _, channel_videos = get_channel_videos(cfg.channel, limit=cfg.max_title_match_candidates)


    print(f"Filtering {len(channel_videos)} titles")

    



    filter_out_set = get_filter_set(filter_out_list)

    filter_in_sets = [get_filter_set(list) for list in filter_in_lists]

    print(f"Filter-in sets: \n {filter_in_sets}")
    print(f"Filter-out set: \n {filter_out_set}")


    exceptions_set = {e.lower() for e in exceptions}
    
    filtered_videos = []


    

    for row in channel_videos:
        title = row["title"]
        words = split_by_chars(title)

        keep_title = True


        scenario = 0
        

        # first filter
        for word in words:
            word = word.lower()

            if (
                word not in exceptions_set and
                overlaps_with(word, filter_out_set)
            ):

                scenario = 1
                keep_title = False

                break  

        # second filter
        if keep_title:
            trigger_words = []
            for filter_in_set in filter_in_sets:
                for word in words:
                    word = word.lower()

                    if overlaps_with(word, filter_in_set):
                        trigger_words.append(word)
                        break

            if len(trigger_words) < len(filter_in_sets):
                keep_title = False
                      

                
                        

                
            


        if keep_title:
            print(f"Accepted video: {title}\n words: {", ".join(trigger_words)} in filter_in_set")
            filtered_videos.append(title)

        elif scenario == 0:
            print(f"Rejected video: {title}\n no words in some filter_in_set")


        elif scenario == 1:
            print(f"Neglected video: {title}\n words in filter_out_set")


    print(f"Kept {len(filtered_videos)} titles")

    return filtered_videos
