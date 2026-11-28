from __future__ import annotations
import json
import math
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
from . import storage as S
from .features import build_profiles

def import_canonical(identifier,tracks,manifest):
    """Validate a canonical CSV and metadata before creating any dataset files."""
    if not isinstance(manifest,dict):raise ValueError("Manifest must be a JSON object")
    if not isinstance(tracks,pd.DataFrame):raise ValueError("Tracks must be a CSV table")
    required={"frame","time_s","player_id","x","y","detected"}
    if not required.issubset(tracks.columns):raise ValueError("CSV requires: "+", ".join(sorted(required)))
    if not tracks.columns.is_unique:raise ValueError("CSV column names must be unique")
    if tracks.empty:raise ValueError("CSV must contain at least one tracking row")
    if len(tracks)>2_000_000:raise ValueError("Use at most two million rows per import")

    def player_id(value):
        if not isinstance(value,(str,int,float,np.integer,np.floating)) or isinstance(value,bool):
            raise ValueError("Each tracking row and player requires a nonempty player_id")
        if isinstance(value,(float,np.floating)) and not math.isfinite(value):
            raise ValueError("Each tracking row and player requires a nonempty player_id")
        value=str(value).strip()
        if not value:raise ValueError("Each tracking row and player requires a nonempty player_id")
        return value

    def positive_number(value,name):
        try:
            if isinstance(value,bool):raise ValueError()
            number=float(value)
        except (TypeError,ValueError,OverflowError):
            raise ValueError(f"{name} must be a positive finite number") from None
        if not math.isfinite(number) or number<=0:
            raise ValueError(f"{name} must be a positive finite number")
        return number

    def positive_integer(value,name):
        if isinstance(value,bool) or not isinstance(value,(int,np.integer)) or not 0<value<=2**53-1:
            raise ValueError(f"{name} must be a positive integer up to 2^53 - 1")
        return int(value)

    def display_text(value,default,name):
        if value is None:return default
        if not isinstance(value,(str,int,float)) or isinstance(value,bool):
            raise ValueError(f"{name} must be text")
        if isinstance(value,float) and not math.isfinite(value):raise ValueError(f"{name} must be text")
        return str(value).strip() or default

    tracks=tracks.copy()
    tracks["player_id"]=tracks.player_id.map(player_id)
    for column,default in [("period",1),("calibration_valid",1)]:
        if column not in tracks:tracks[column]=default
    for column in ["frame","time_s","x","y","detected","period","calibration_valid"]:
        try:tracks[column]=pd.to_numeric(tracks[column],errors="raise")
        except (TypeError,ValueError,OverflowError):
            raise ValueError(f"CSV column {column} must contain numeric values") from None
        if column in ("x","y"):
            if np.isinf(tracks[column]).any():raise ValueError(f"{column} cannot contain infinite coordinates")
        elif tracks[column].isna().any() or not np.isfinite(tracks[column]).all():
            raise ValueError(f"{column} must contain finite values")
    if (tracks.frame<0).any() or (tracks.frame%1!=0).any() or (tracks.frame>2**53-1).any():
        raise ValueError("frame must contain nonnegative whole numbers up to 2^53 - 1")
    if (tracks.time_s<0).any():raise ValueError("time_s cannot be negative")
    if (tracks.period<1).any() or (tracks.period%1!=0).any():raise ValueError("period must contain positive whole numbers")
    if not tracks.calibration_valid.isin([0,1]).all():raise ValueError("calibration_valid must be 0 or 1")
    if not tracks.detected.isin([-1,0,1]).all():raise ValueError("detected must be -1, 0 or 1")
    tracks["frame"]=tracks.frame.astype("int64")
    # Check after numeric conversion: CSV frames "1" and "1.0" are the same sample.
    if tracks.duplicated(["frame","player_id"]).any():raise ValueError("Duplicate player/frame rows")
    fps=positive_number(manifest.get("sampling_hz"),"sampling_hz")
    if fps>120:raise ValueError("Set sampling_hz between 0 and 120")
    if "track_id" not in tracks:tracks["track_id"]=tracks.player_id
    manifest={**manifest,"id":identifier,"source_kind":"imported_tracking","created":S.now(),"video":None}
    if not isinstance(manifest.get("source"),str) or not manifest["source"].strip():
        raise ValueError("A source description is required")
    manifest["source"]=manifest["source"].strip()
    manifest["sampling_hz"]=fps
    manifest["title"]=display_text(manifest.get("title"),identifier,"title")
    manifest["match_id"]=display_text(manifest.get("match_id"),identifier,"match_id")
    orientation=manifest.get("coordinate_orientation")
    if "coordinate_orientation" in manifest and orientation not in ("stadium","attack_right"):
        raise ValueError("coordinate_orientation must be stadium or attack_right")
    people=manifest.get("players")
    if not isinstance(people,list) or not people or not all(isinstance(p,dict) for p in people):
        raise ValueError("Manifest players must be a nonempty list of player objects")
    people=[dict(p) for p in people]
    counts=tracks.groupby("player_id").size()
    seen=set()
    for p in people:
        pid=p["player_id"]=player_id(p.get("player_id"))
        if pid in seen:raise ValueError("Manifest contains duplicate player_id entries")
        seen.add(pid)
        p["eligible_frames"]=positive_integer(p.get("eligible_frames"),"Each player's eligible_frames")
        if counts.get(pid,0)>p["eligible_frames"]:raise ValueError("eligible_frames is smaller than supplied observations")
        p["name"]=display_text(p.get("name"),pid,"Player name")
        p["team"]=display_text(p.get("team"),"Unconfirmed","Player team")
        for flag in ("direction_known","identity_verified"):
            if not isinstance(p.get(flag,False),bool):raise ValueError(f"{flag} must be a JSON boolean")
            p.setdefault(flag,False)
        if orientation=="stadium" and p["direction_known"]:
            raise ValueError("direction_known requires coordinates normalised to attack right")
        p["playing_seconds"]=positive_number(p.get("playing_seconds",p["eligible_frames"]/fps),"playing_seconds")
    if seen!=set(tracks.player_id):raise ValueError("Manifest must describe every player_id exactly")
    manifest["players"]=people
    minimum_frames=max(int(tracks.frame.nunique()),max(p["eligible_frames"] for p in people))
    manifest["total_sampled_frames"]=positive_integer(manifest.get("total_sampled_frames",minimum_frames),"total_sampled_frames")
    if manifest["total_sampled_frames"]<minimum_frames:
        raise ValueError("total_sampled_frames cannot be smaller than supplied frames or eligible_frames")
    inferred_duration=max(float(tracks.time_s.max())+1/fps,manifest["total_sampled_frames"]/fps,max(p["playing_seconds"] for p in people))
    manifest["duration_seconds"]=positive_number(manifest.get("duration_seconds",inferred_duration),"duration_seconds")
    if manifest["duration_seconds"]<float(tracks.time_s.max()):
        raise ValueError("duration_seconds cannot be smaller than the last tracking timestamp")
    d=S.dataset_dir(identifier,True);S.write_json(d/"manifest.json",manifest);S.save_tracks(identifier,tracks);build_profiles(identifier)
    return manifest
