# Import libraries
import streamlit as st
import cv2
import os
import time
import json
import base64
from dotenv import load_dotenv

from moviepy.video.io.ffmpeg_tools import ffmpeg_extract_subclip
import yt_dlp
from yt_dlp.utils import download_range_func

from openai import AzureOpenAI

# -------------------------
# Default configuration
# -------------------------
SEGMENT_DURATION = 20  # seconds. Set to 0 to not split
SYSTEM_PROMPT_DEFAULT = (
    "You are an expert on Video Analysis. You will be shown a series of images from a video. "
    "Describe what is happening in the video, including the objects, actions, and any other relevant details. "
    "Be as specific and detailed as possible."
)
USER_PROMPT_DEFAULT = "These are the frames from the video."
DEFAULT_TEMPERATURE = 0.2
RESIZE_OF_FRAMES = 2         # 0 means no resize
SECONDS_PER_FRAME = 1.0      # sampling rate


# -------------------------
# Load configuration
# -------------------------
load_dotenv(override=True)

aoai_endpoint = os.environ["AZURE_OPENAI_ENDPOINT"]
aoai_apikey = os.environ["AZURE_OPENAI_API_KEY"]
aoai_apiversion = os.environ["AZURE_OPENAI_API_VERSION"]
aoai_deployment = os.environ["AZURE_OPENAI_DEPLOYMENT_NAME"]

system_prompt_env = os.environ.get("SYSTEM_PROMPT", SYSTEM_PROMPT_DEFAULT)

print(f"aoai_endpoint: {aoai_endpoint}, aoai_deployment: {aoai_deployment}")

aoai_client = AzureOpenAI(
    api_version=aoai_apiversion,
    azure_endpoint=aoai_endpoint,
    api_key=aoai_apikey
)

# -------------------------
# Helpers
# -------------------------
def process_video(video_path, seconds_per_frame=SECONDS_PER_FRAME, resize=RESIZE_OF_FRAMES, output_dir=None):
    """
    Extract frames from a local video and return them as base64 JPG strings.
    - seconds_per_frame: sample one frame every N seconds (can be float)
    - resize: integer ratio (2 means half size). 0 means no resize.
    - output_dir: if not None, frames are saved there
    """
    base64_frames = []

    video = cv2.VideoCapture(video_path)
    if not video.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(video.get(cv2.CAP_PROP_FPS) or 0)

    if fps <= 0:
        # fallback: assume 25 fps if unknown
        fps = 25.0

    frames_to_skip = max(1, int(round(fps * float(seconds_per_frame))))
    curr_frame = 0

    # Prepare output folder if saving frames
    frame_count = 1
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    while curr_frame < total_frames:
        video.set(cv2.CAP_PROP_POS_FRAMES, curr_frame)
        success, frame = video.read()
        if not success:
            break

        if resize and int(resize) > 0:
            h, w, _ = frame.shape
            frame = cv2.resize(frame, (max(1, w // int(resize)), max(1, h // int(resize))))

        ok, buffer = cv2.imencode(".jpg", frame)
        if not ok:
            curr_frame += frames_to_skip
            continue

        if output_dir:
            frame_filename = os.path.join(
                output_dir,
                f"{os.path.splitext(os.path.basename(video_path))[0]}_frame_{frame_count}.jpg"
            )
            with open(frame_filename, "wb") as f:
                f.write(buffer)
            frame_count += 1

        base64_frames.append(base64.b64encode(buffer).decode("utf-8"))
        curr_frame += frames_to_skip

    video.release()
    print(f"Extracted {len(base64_frames)} frames from {video_path}")
    return base64_frames


def analyze_video(base64_frames, system_prompt, user_prompt, temperature, max_tokens=2048):
    """
    Send frames to Azure OpenAI and return text description.
    """
    try:
        response = aoai_client.chat.completions.create(
            model=aoai_deployment,  # this is your Azure deployment name
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
                {
                    "role": "user",
                    "content": [
                        *[
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpg;base64,{b64}",
                                    "detail": "auto"
                                }
                            }
                            for b64 in base64_frames
                        ]
                    ],
                },
            ],
            temperature=float(temperature),
            max_tokens=int(max_tokens),
        )

        # Safer extraction
        json_response = json.loads(response.model_dump_json())
        return json_response["choices"][0]["message"]["content"]

    except Exception as ex:
        return f"ERROR: {ex}"


def split_video(video_path, output_dir, segment_length=180):
    """
    Split video into N-second segments. If segment_length == 0, do not split.
    Yields segment file paths.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    duration = total_frames / fps

    if segment_length == 0:
        segment_length = int(duration) if duration > 0 else 1

    os.makedirs(output_dir, exist_ok=True)

    for start_time in range(0, int(duration), int(segment_length)):
        end_time = min(start_time + int(segment_length), duration)
        output_file = os.path.join(
            output_dir,
            f"{os.path.splitext(os.path.basename(video_path))[0]}_segment_{start_time}-{int(end_time)}_secs.mp4"
        )
        ffmpeg_extract_subclip(video_path, start_time, end_time, targetname=output_file)
        yield output_file


def download_youtube_segment(url, start, end, out_file):
    """
    Download a segment from YouTube using yt-dlp.
    Creates a fresh YoutubeDL instance per segment to avoid options mutation issues.
    """
    ydl_opts = {
        "format": "(bestvideo[vcodec^=av01]/bestvideo[vcodec^=vp9]/bestvideo)+bestaudio/best",
        "outtmpl": out_file,
        "download_ranges": download_range_func(None, [(start, end)]),
        "force_keyframes_at_cuts": True,
        "quiet": True,
        "no_warnings": True,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])


def resolve_downloaded_filename(base_path):
    """
    yt-dlp may save with a different extension depending on selected format.
    Try a few common ones.
    """
    if os.path.exists(base_path):
        return base_path
    for ext in [".mp4", ".mkv", ".webm"]:
        if os.path.exists(base_path + ext):
            return base_path + ext
    return None


def execute_video_processing(st, segment_path, system_prompt, user_prompt, temperature,
                            seconds_per_frame, resize, save_frames):
    st.write(f"Video: {os.path.basename(segment_path)}")
    st.video(segment_path)

    with st.spinner(f"Analyzing: {os.path.basename(segment_path)}"):
        # Extract frames
        frames_dir = "frames" if save_frames else None
        t0 = time.time()
        base64_frames = process_video(
            segment_path,
            seconds_per_frame=seconds_per_frame,
            resize=resize,
            output_dir=frames_dir
        )
        t1 = time.time()

        st.caption(f"Extracted {len(base64_frames)} frames in {t1 - t0:.2f}s")

        # Analyze frames with GPT-4o
        t2 = time.time()
        analysis = analyze_video(
            base64_frames=base64_frames,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            max_tokens=2048
        )
        t3 = time.time()

        st.caption(f"Analysis time: {t3 - t2:.2f}s")

    st.success("Done.")
    return analysis


# -------------------------
# Streamlit UI
# -------------------------
st.set_page_config(
    page_title="Video Analysis with GPT-4o (No Audio)",
    layout="centered",
    initial_sidebar_state="auto",
)

st.title("Video Analysis with GPT-4o (No Audio)")

with st.sidebar:
    file_or_url = st.selectbox("Video source:", ["File", "URL"], index=0)

    initial_split = 0
    continuous_transmission = False
    if file_or_url == "URL":
        continuous_transmission = st.checkbox("Continuous transmission", False)
        if continuous_transmission:
            initial_split = SEGMENT_DURATION

    seconds_split = st.number_input(
        "Seconds to split the video (0 = no split)",
        value=int(initial_split),
        min_value=0
    )

    seconds_per_frame = float(st.text_input(
        "Seconds per frame (e.g., 1 or 0.5)",
        value=str(SECONDS_PER_FRAME)
    ))

    resize = st.number_input(
        "Frame resize ratio (0 = no resize, 2 = half size)",
        value=int(RESIZE_OF_FRAMES),
        min_value=0
    )

    save_frames = st.checkbox('Save frames to folder "frames"', False)

    temperature = float(st.number_input("Temperature", value=float(DEFAULT_TEMPERATURE)))

    system_prompt = st.text_area("System Prompt", value=system_prompt_env, height=140)
    user_prompt = st.text_area("User Prompt", value=USER_PROMPT_DEFAULT, height=60)


# Prepare folders
segments_dir = "segments"
video_dir = "video"
os.makedirs(segments_dir, exist_ok=True)
os.makedirs(video_dir, exist_ok=True)

# Input
if file_or_url == "File":
    video_file = st.file_uploader("Upload a video file", type=["mp4", "avi", "mov", "mkv", "webm"])
else:
    url = st.text_area("Enter the URL:", value="https://www.youtube.com/watch?v=Y6kHpAeIr4c", height=50)


# Run
if st.button("Analyze video", use_container_width=True, type="primary"):

    if file_or_url == "URL":
        st.write(f"Analyzing URL: {url}")

        # Determine video duration
        with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True}) as ydl:
            info = ydl.extract_info(url, download=False)

        video_duration = int(info.get("duration", 0))

        # Continuous transmission mode: treat as long stream
        if continuous_transmission:
            video_duration = 48 * 60 * 60  # 48 hours (your choice)

        # Segment duration
        if seconds_split == 0:
            segment_duration = 180 if continuous_transmission else max(1, video_duration)
        else:
            segment_duration = int(seconds_split)

        for start in range(0, video_duration, segment_duration):
            end = min(start + segment_duration, video_duration)
            base_name = os.path.join(segments_dir, f"segment_{start}-{end}")

            with st.spinner(f"Downloading segment {start}-{end} seconds..."):
                try:
                    download_youtube_segment(url, start, end, base_name + ".mp4")
                except Exception as ex:
                    st.error(f"Download error: {ex}")
                    break

            segment_path = resolve_downloaded_filename(base_name)
            if not segment_path:
                st.error("Could not find the downloaded segment file.")
                break

            analysis = execute_video_processing(
                st,
                segment_path=segment_path,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
                seconds_per_frame=seconds_per_frame,
                resize=resize,
                save_frames=save_frames
            )

            st.markdown(f"### Description\n{analysis}")

            # Optional: delete segment to save space
            try:
                os.remove(segment_path)
            except:
                pass

    else:
        if video_file is None:
            st.warning("Please upload a video file.")
        else:
            os.makedirs("temp", exist_ok=True)
            video_path = os.path.join("temp", video_file.name)

            try:
                with open(video_path, "wb") as f:
                    f.write(video_file.getbuffer())

                # Split and process
                for segment_path in split_video(video_path, segments_dir, seconds_split):
                    analysis = execute_video_processing(
                        st,
                        segment_path=segment_path,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        temperature=temperature,
                        seconds_per_frame=seconds_per_frame,
                        resize=resize,
                        save_frames=save_frames
                    )

                    st.markdown(f"### Description\n{analysis}")

                    # Optional: delete segment
                    try:
                        os.remove(segment_path)
                    except:
                        pass

            except Exception as ex:
                st.error(f"ERROR: {ex}")