from flask import Flask, render_template, request, redirect
import os
import time
from simple_analysis import run_simple_analysis
from flask import Response
from running_analysis import run_running_analysis
from motion_analysis import run_motion_analysis
from gender_analysis import run_gender_analysis
from advanced_analysis import analyze_video_description
from tracking_analysis import run_tracking_analysis
from flask import request
from tracking_analysis import run_tracking_analysis
from preview_tracking import generate_preview_frame
from i3d_analysis import run_i3d_stampede_detection
from protest_analysis import run_protest_detection
from crime_analysis import run_crime_detection

app = Flask(__name__)


UPLOAD_FOLDER = "uploads"
STATIC_FOLDER = "static"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(STATIC_FOLDER, exist_ok=True)


@app.route("/")
def upload():
    return render_template("upload.html")


@app.route("/upload", methods=["POST"])
def upload_video():
    video = request.files["video"]
    save_path = os.path.join(UPLOAD_FOLDER, "input.mp4")
    video.save(save_path)
    return redirect("/analysis")


@app.route("/analysis")
def analysis():
    return render_template("analysis.html")


@app.route("/simple")
def simple():
    return render_template("simple.html")

@app.route("/advanced")
def advanced():
    return render_template("advanced.html")

@app.route("/deep")
def deep():
    return render_template("deep.html")

@app.route("/crime")
def crime():
    return render_template("crime.html")

@app.route("/monitoring")
def monitoring():
    return render_template("monitoring.html")


@app.route("/run_simple")
def run_simple():
    input_video = "uploads/input.mp4"
    output_video = "static/output_simple.mp4"

    run_simple_analysis(input_video, output_video)

    return render_template(
        "simple.html",
        video_ready=True,
        cache_id=int(time.time())
    )

@app.route("/run_running")
def run_running():
    input_video = "uploads/input.mp4"
    output_video = "static/output_running.mp4"

    run_running_analysis(input_video, output_video)

    return render_template(
        "simple.html",
        running_video_ready=True,
        running_cache_id=int(time.time())
    )
@app.route("/run_motion")
def run_motion():
    input_video = "uploads/input.mp4"
    output_video = "static/output_motion.mp4"

    run_motion_analysis(input_video, output_video)

    return render_template(
        "simple.html",
        motion_video_ready=True,
        motion_cache_id=int(time.time())
    )
@app.route("/run_gender")
def run_gender():
    input_video = "uploads/input.mp4"
    output_video = "static/output_gender.mp4"

    run_gender_analysis(input_video, output_video)

    return render_template(
        "simple.html",
        gender_video_ready=True,
        gender_cache_id=int(time.time())
    )
@app.route("/run_advanced")
def run_advanced():
    description = analyze_video_description("uploads/input.mp4")
    return render_template(
        "advanced.html",
        description=description
    )
@app.route("/run_tracking", methods=["POST"])
def run_tracking():
    target_id = int(request.form.get("person_id"))

    run_tracking_analysis(
        "uploads/input.mp4",
        "static/output_tracking.mp4",
        target_id
    )

    return render_template(
        "advanced.html",
        tracking_video_ready=True,
        tracking_cache_id=int(time.time())
    )
@app.route("/select_person")
def select_person():
    preview_path = "static/preview_ids.jpg"
    generate_preview_frame("uploads/input.mp4", preview_path)

    return render_template("select_person.html")
@app.route("/track_selected", methods=["POST"])
def track_selected():
    target_id = int(request.form.get("person_id"))

    run_tracking_analysis(
        "uploads/input.mp4",
        "static/output_tracking.mp4",
        target_id
    )

    return render_template(
        "select_person.html",
        tracking_video_ready=True,
        tracking_cache_id=int(time.time())
    )
@app.route("/run_i3d_stampede")
def run_i3d_stampede():
    result = run_i3d_stampede_detection("uploads/input.mp4")

    return render_template(
        "deep.html",
        i3d_result=result
    )
@app.route("/run_protest")
def run_protest():
    count = run_protest_detection(
        "uploads/input.mp4",
        "static/output_protest.mp4"
    )

    return render_template(
        "protest.html",
        protest_detected=True,
        protest_count=count,
        cache_id=int(time.time())
    )
@app.route("/run_crime")
def run_crime():
    count = run_crime_detection(
        "uploads/input.mp4",
        "static/output_crime.mp4"
    )

    return render_template(
        "crime.html",
        crime_detected=True,
        suspicious_count=count,
        cache_id=int(time.time())
    )
if __name__ == "__main__":
    app.run(debug=True)