"""Voila UI and acquisition/prediction helpers for the juice spectrometer."""

import asyncio
import base64
from datetime import datetime
from html import escape
from pathlib import Path
import queue
import threading
import time

import ipywidgets as widgets
import joblib
import numpy as np
import pandas as pd
import serial
from IPython.display import display
from serial.tools import list_ports

from juice_calibration import (
    JUICE_TYPES,
    predict_concentration_interval,
    predict_juice_probabilities,
)


CHANNELS = [*(f"F{i}" for i in range(1, 9)), "VIS"]
LDA_CONFIDENCE_THRESHOLD = 0.70
CONCENTRATION_CI_RELATIVE_LIMIT = 0.20
BAUD_RATE = 115200
REQUIRED_ROUNDS = 3
SAMPLE_TIMEOUT_SECONDS = 240
CALIBRATION_COLUMNS = [
    "Date",
    "Time",
    "Sample name",
    "Juice type",
    "Juice concentration",
    *(f"F{i}" for i in range(1, 9)),
]
RESULT_COLUMNS = [
    "measurement_date",
    "measurement_time",
    "sample_name",
    "juice_type",
    "juice_type_confidence",
    "juice_type_status",
    "dilution_fraction",
    "concentration_status",
    *CHANNELS,
]


def load_models(model_directory):
    """Load and validate the updated LDA and cubic interval model bundles."""
    directory = Path(model_directory)
    lda_bundle = joblib.load(directory / "temperature_scaled_lda.joblib")
    regression_bundle = joblib.load(
        directory / "cubic_concentration_regression.joblib"
    )

    required_lda = {"classifier", "temperature", "feature_names", "class_names"}
    required_regression = {
        "models",
        "bootstrap_models",
        "juice_types",
        "feature_names",
    }
    if not required_lda.issubset(lda_bundle):
        raise ValueError("The LDA model file is missing required metadata.")
    if not required_regression.issubset(regression_bundle):
        raise ValueError("The concentration model file is missing required metadata.")

    classifier = lda_bundle["classifier"]
    temperature = float(lda_bundle["temperature"])
    lda_features = list(lda_bundle["feature_names"])
    regression_features = list(regression_bundle["feature_names"])
    classes = list(lda_bundle["class_names"])

    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("The LDA temperature must be a finite positive number.")
    if list(classifier.classes_) != classes:
        raise ValueError("LDA class labels do not match the saved model metadata.")
    if classifier.n_features_in_ != len(lda_features):
        raise ValueError("LDA feature metadata does not match the saved classifier.")
    if not hasattr(classifier, "predict_log_proba"):
        raise ValueError("The saved LDA must provide log-probabilities for calibration.")
    if set(lda_features) - set(CHANNELS) or set(regression_features) - set(CHANNELS):
        raise ValueError("A model requests sensor channels not collected by this app.")
    if set(classes) != set(JUICE_TYPES) or set(regression_bundle["juice_types"]) != set(
        JUICE_TYPES
    ):
        raise ValueError("The LDA and concentration models have different juice labels.")
    if regression_features != [f"F{i}" for i in range(1, 9)]:
        raise ValueError("The cubic model must use sensor channels F1 through F8 in order.")
    for juice in JUICE_TYPES:
        if juice not in regression_bundle["models"]:
            raise ValueError(f"The cubic bundle is missing the {juice} model.")
        if not regression_bundle["bootstrap_models"].get(juice):
            raise ValueError(f"The cubic bundle is missing {juice} bootstrap models.")

    return lda_bundle, regression_bundle


class SerialLineReader:
    """Continuously drain serial output and queue only lines for an active sample."""

    def __init__(self, serial_connection):
        self.serial_connection = serial_connection
        self.lines = queue.Queue()
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.active_since = None
        self.error = None
        self.thread = threading.Thread(target=self._read_forever, daemon=True)
        self.thread.start()

    def _read_forever(self):
        try:
            while not self.stop_event.is_set():
                read_started = time.monotonic()
                raw_line = self.serial_connection.readline()
                if not raw_line:
                    continue
                line = raw_line.decode("utf-8", errors="replace").strip()
                with self.lock:
                    if self.active_since is not None and read_started >= self.active_since:
                        self.lines.put(line)
        except (serial.SerialException, OSError) as error:
            self.error = error
            self.stop_event.set()

    def begin_collection(self):
        with self.lock:
            self._discard_queued_lines()
            self.active_since = time.monotonic()

    def get_line(self, timeout=0.5):
        try:
            return self.lines.get(timeout=timeout)
        except queue.Empty:
            if self.error is not None:
                raise RuntimeError(f"Serial reader failed: {self.error}") from self.error
            if self.stop_event.is_set():
                raise RuntimeError("Serial reader stopped unexpectedly.")
            return None

    def end_collection(self):
        with self.lock:
            self.active_since = None
            self._discard_queued_lines()

    def _discard_queued_lines(self):
        while True:
            try:
                self.lines.get_nowait()
            except queue.Empty:
                break

    def close(self):
        self.end_collection()
        self.stop_event.set()
        self.thread.join(timeout=2)
        if self.thread.is_alive():
            raise TimeoutError(
                "Serial reader did not stop; leave the Arduino connected and retry."
            )


def collect_three_each(reader, timeout_seconds=SAMPLE_TIMEOUT_SECONDS, on_progress=None):
    """Collect three LED-off/on pairs and return light mean minus dark mean."""
    by_state = {"light": [], "dark": []}
    expected_states = ["dark", "light"] * REQUIRED_ROUNDS
    next_state_index = 0
    state = None
    current_reading = None
    deadline = time.monotonic() + timeout_seconds

    while next_state_index < len(expected_states):
        if time.monotonic() >= deadline:
            counts = {name: len(readings) for name, readings in by_state.items()}
            raise TimeoutError(
                f"Timed out after {timeout_seconds} seconds; received {counts}. "
                "Check the Arduino connection and that its sketch is running."
            )

        line = reader.get_line(timeout=0.5)
        if line is None:
            continue
        if "[CYCLE] LED ON PERIOD" in line:
            state = "light" if expected_states[next_state_index] == "light" else None
            current_reading = None
            continue
        if "[CYCLE] LED OFF PERIOD" in line:
            state = "dark" if expected_states[next_state_index] == "dark" else None
            current_reading = None
            continue
        if "[SENSOR] Starting measurement" in line:
            current_reading = (
                {} if state == expected_states[next_state_index] else None
            )
            continue

        if state is None or current_reading is None or ":" not in line:
            continue
        label, raw_value = line.split(":", 1)
        label = label.strip().upper()
        if label not in CHANNELS:
            continue
        try:
            current_reading[label] = int(raw_value.strip())
        except ValueError:
            continue

        if all(channel in current_reading for channel in CHANNELS):
            by_state[state].append(current_reading.copy())
            if on_progress is not None:
                on_progress(state, len(by_state[state]))
            next_state_index += 1
            current_reading = None
            state = None

    corrected = {}
    for channel in CHANNELS:
        light_mean = np.mean([row[channel] for row in by_state["light"]])
        dark_mean = np.mean([row[channel] for row in by_state["dark"]])
        corrected[channel] = float(light_mean - dark_mean)
    return corrected


def classify_juice(corrected_channels, lda_bundle):
    """Return the LDA class and its maximum temperature-scaled class score."""
    counts = [corrected_channels[f"F{i}"] for i in range(1, 9)]
    result = predict_juice_probabilities(lda_bundle, counts)
    class_name = result["predicted_juice_type"]
    return class_name, float(result[f"probability_{class_name}"])


def estimate_concentration(corrected_channels, juice_type, regression_bundle):
    """Predict concentration percent and its saved-bootstrap 90% interval."""
    counts = [corrected_channels[f"F{i}"] for i in range(1, 9)]
    interval = predict_concentration_interval(regression_bundle, juice_type, counts)
    prediction = float(interval["prediction_percent"])
    lower = float(interval["lower_90_percent"])
    upper = float(interval["upper_90_percent"])
    if not np.isfinite([prediction, lower, upper]).all():
        raise ValueError("The cubic model returned missing or infinite results.")

    # Use the larger endpoint distance as a conservative symmetric ± interval.
    uncertainty = max(abs(prediction - lower), abs(upper - prediction))
    if prediction <= 0 or uncertainty > CONCENTRATION_CI_RELATIVE_LIMIT * prediction:
        status = "cannot calculate concentration"
        accepted_prediction = None
    else:
        status = "estimated"
        accepted_prediction = prediction
    return {
        "prediction_percent": accepted_prediction,
        "lower_90_percent": lower,
        "upper_90_percent": upper,
        "uncertainty_percent_points": uncertainty,
        "status": status,
    }


def analyse_reading(corrected_channels, options, lda_bundle, regression_bundle):
    """Apply the selected flowchart route and return explicit result/status fields."""
    identify_type = options["identify_type"]
    estimate_dilution = options["estimate_concentration"]
    known_type = options.get("known_juice_type")
    known_dilution = options.get("known_dilution_fraction")
    prediction = {
        "juice_type": None,
        "juice_type_confidence": None,
        "juice_type_status": "not requested",
        "dilution_fraction": None,
        "concentration_status": "not requested",
        "concentration_interval_90": None,
    }

    if identify_type:
        juice_type, confidence = classify_juice(corrected_channels, lda_bundle)
        prediction["juice_type_confidence"] = confidence
        if confidence < LDA_CONFIDENCE_THRESHOLD:
            prediction["juice_type_status"] = "not determined: confidence below 70%"
        else:
            prediction["juice_type"] = juice_type
            prediction["juice_type_status"] = "identified"
    elif known_type is not None:
        prediction["juice_type"] = known_type
        prediction["juice_type_status"] = "provided"

    if known_dilution is not None:
        prediction["dilution_fraction"] = float(known_dilution)
        prediction["concentration_status"] = "provided"
    elif estimate_dilution:
        if identify_type and prediction["juice_type"] is None:
            prediction["concentration_status"] = (
                "not determined: juice type confidence below 70%"
            )
        elif prediction["juice_type"] is not None:
            result = estimate_concentration(
                corrected_channels, prediction["juice_type"], regression_bundle
            )
            prediction["concentration_interval_90"] = (
                result["lower_90_percent"],
                result["upper_90_percent"],
                result["uncertainty_percent_points"],
            )
            prediction["concentration_status"] = result["status"]
            if result["prediction_percent"] is not None:
                prediction["dilution_fraction"] = (
                    result["prediction_percent"] / 100
                )

    return prediction


def build_app(model_directory=None):
    """Build the interactive Voila app; hardware opens only after user action."""
    model_directory = Path(model_directory or Path.cwd())
    lda_bundle, regression_bundle = load_models(model_directory)
    juice_classes = list(lda_bundle["class_names"])

    state = {
        "mode": None,
        "serial_connection": None,
        "serial_reader": None,
        "results": [],
        "calibration_results": [],
    }

    header = widgets.HTML(
        "<h1 style='margin:0;color:#17324d'>Juice spectrometer</h1>"
        "<p style='margin:4px 0;color:#526477'>Measurement and calibration</p>"
    )
    status = widgets.HTML()
    result_area = widgets.VBox()
    results_table = widgets.Output()
    calibration_table = widgets.Output()

    def set_status(message, color="#526477"):
        status.value = (
            f"<div style='padding:10px;border-radius:8px;"
            f"background:#f4f6f8;color:{color}'>{escape(message)}</div>"
        )

    ports = widgets.Dropdown(
        options=[],
        description="Serial port:",
        style={"description_width": "initial"},
        layout=widgets.Layout(width="min(100%, 620px)"),
    )
    refresh_ports_button = widgets.Button(description="Refresh ports")
    connect_button = widgets.Button(description="Connect", button_style="primary")
    disconnect_button = widgets.Button(description="Disconnect", disabled=True)
    identify_checkbox = widgets.Checkbox(
        value=True, description="Identify juice type"
    )
    concentration_checkbox = widgets.Checkbox(
        value=True, description="Estimate concentration"
    )
    known_type = widgets.Dropdown(
        options=juice_classes,
        description="Known juice:",
        style={"description_width": "initial"},
        layout=widgets.Layout(width="min(100%, 420px)"),
    )
    concentration_known = widgets.Checkbox(
        value=False, description="Concentration is known"
    )
    known_concentration = widgets.BoundedFloatText(
        value=100,
        min=0.1,
        max=100,
        step=0.1,
        description="Known juice (%):",
        style={"description_width": "initial"},
        layout=widgets.Layout(width="min(100%, 420px)"),
    )
    sample_name = widgets.Text(
        description="Sample name:",
        placeholder="For example, sample 01",
        style={"description_width": "initial"},
        layout=widgets.Layout(width="min(100%, 520px)"),
    )
    measure_button = widgets.Button(
        description="Measure and analyse",
        button_style="primary",
        disabled=True,
        layout=widgets.Layout(min_width="220px", height="42px"),
    )
    download_area = widgets.HTML()
    calibration_sample_name = widgets.Text(
        description="Sample name:",
        placeholder="Enter calibration sample name",
        style={"description_width": "initial"},
        layout=widgets.Layout(width="min(100%, 520px)"),
    )
    calibration_juice_type = widgets.Dropdown(
        options=[("Select juice type", None), *[(name, name) for name in JUICE_TYPES]],
        value=None,
        description="Juice type:",
        style={"description_width": "initial"},
        layout=widgets.Layout(width="min(100%, 420px)"),
    )
    calibration_concentration = widgets.Text(
        description="Juice concentration (%):",
        placeholder="Enter a value from 0 to 100",
        style={"description_width": "initial"},
        layout=widgets.Layout(width="min(100%, 420px)"),
    )
    calibration_measure_button = widgets.Button(
        description="Collect calibration measurement",
        button_style="primary",
        disabled=True,
        layout=widgets.Layout(min_width="280px", height="42px"),
    )
    calibration_download = widgets.HTML()

    analyze_button = widgets.Button(
        description="Measure / analyse a sample",
        button_style="primary",
        layout=widgets.Layout(min_width="280px", height="48px"),
    )
    calibration_mode_button = widgets.Button(
        description="Collect data for calibration",
        layout=widgets.Layout(min_width="280px", height="48px"),
    )
    mode_buttons = widgets.HBox(
        [analyze_button, calibration_mode_button],
        layout=widgets.Layout(flex_flow="row wrap", gap="12px"),
    )
    mode_intro = widgets.HTML(
        "<h2>Choose a mode</h2>"
        "<p>Use analysis for a juice-type/concentration estimate, or calibration "
        "to collect labelled training data as a separate CSV.</p>"
    )
    connection_panel = widgets.VBox(
        [
            widgets.HTML("<h3>Connect the spectrometer</h3>"),
            widgets.HTML(
                "<p>Select the Arduino serial port. Keep the same sensor and "
                "illumination arrangement for each sample.</p>"
            ),
            widgets.HBox(
                [ports, refresh_ports_button],
                layout=widgets.Layout(flex_flow="row wrap", gap="8px"),
            ),
            widgets.HBox(
                [connect_button, disconnect_button],
                layout=widgets.Layout(flex_flow="row wrap", gap="8px"),
            ),
        ],
        layout=widgets.Layout(display="none"),
    )
    analysis_panel = widgets.VBox(
        [
            widgets.HTML(
                "<h3>Analysis settings</h3>"
                "<p>The saved LDA requires at least 70% temperature-scaled "
                "confidence. A cubic per-juice model estimates concentration "
                "with its saved 90% interval.</p>"
            ),
            identify_checkbox,
            concentration_checkbox,
            known_type,
            concentration_known,
            known_concentration,
            sample_name,
            widgets.HTML(
                "<p>Place the sample in the instrument, then start the measurement.</p>"
            ),
            measure_button,
        ],
        layout=widgets.Layout(display="none", gap="8px"),
    )
    calibration_panel = widgets.VBox(
        [
            widgets.HTML(
                "<h3>Calibration sample</h3>"
                "<p>Enter the known label and concentration for this sample. "
                "Each completed measurement is added to the calibration CSV.</p>"
            ),
            calibration_sample_name,
            calibration_juice_type,
            calibration_concentration,
            widgets.HTML(
                "<p>Place the sample in the instrument, then collect its sensor readings.</p>"
            ),
            calibration_measure_button,
        ],
        layout=widgets.Layout(display="none", gap="8px"),
    )
    mode_change_button = widgets.Button(
        description="Choose a different mode",
        layout=widgets.Layout(min_width="190px", display="none"),
    )
    analysis_results_panel = widgets.VBox(
        [
            widgets.HTML("<h3>Analysis results</h3>"),
            results_table,
            download_area,
        ],
        layout=widgets.Layout(display="none"),
    )
    calibration_results_panel = widgets.VBox(
        [
            widgets.HTML("<h3>Calibration data</h3>"),
            calibration_table,
            calibration_download,
        ],
        layout=widgets.Layout(display="none"),
    )

    def update_known_inputs(_=None):
        known_type.layout.display = (
            "" if concentration_checkbox.value and not identify_checkbox.value else "none"
        )
        concentration_known.layout.display = (
            "" if identify_checkbox.value and concentration_checkbox.value else "none"
        )
        concentration_known.value = (
            concentration_known.value
            if identify_checkbox.value and concentration_checkbox.value
            else False
        )
        known_concentration.layout.display = (
            ""
            if identify_checkbox.value
            and (
                not concentration_checkbox.value
                or concentration_known.value
            )
            else "none"
        )

    identify_checkbox.observe(update_known_inputs, names="value")
    concentration_checkbox.observe(update_known_inputs, names="value")
    concentration_known.observe(update_known_inputs, names="value")
    update_known_inputs()

    def refresh_ports(_=None):
        found_ports = list(list_ports.comports())
        ports.options = [
            (f"{port.device} — {port.description}", port.device)
            for port in found_ports
        ]
        if found_ports:
            set_status(f"Found {len(found_ports)} serial port(s).")
        else:
            set_status("No serial ports found. Connect the Arduino and refresh.")

    def disconnect(_=None):
        reader = state["serial_reader"]
        connection = state["serial_connection"]
        try:
            if reader is not None:
                reader.close()
            if connection is not None and connection.is_open:
                connection.close()
        except (serial.SerialException, OSError, TimeoutError) as error:
            set_status(f"Could not close the serial connection: {error}", "#b42318")
            return
        state["serial_reader"] = None
        state["serial_connection"] = None
        disconnect_button.disabled = True
        measure_button.disabled = True
        calibration_measure_button.disabled = True
        set_status("Serial connection closed.")

    def connect(_=None):
        if not ports.value:
            set_status("Select a serial port before connecting.", "#b42318")
            return
        try:
            if state["serial_reader"] is not None or state["serial_connection"] is not None:
                disconnect()
            connection = serial.Serial(ports.value, BAUD_RATE, timeout=1)
            time.sleep(2)
            connection.reset_input_buffer()
            state["serial_connection"] = connection
            state["serial_reader"] = SerialLineReader(connection)
            disconnect_button.disabled = False
            measure_button.disabled = False
            calibration_measure_button.disabled = False
            set_status(f"Connected to {ports.value} at {BAUD_RATE} baud.")
        except (serial.SerialException, OSError, TimeoutError, RuntimeError) as error:
            set_status(f"Could not connect: {error}", "#b42318")

    def render_results():
        if not state["results"]:
            results_table.clear_output()
            download_area.value = ""
            return

        frame = pd.DataFrame(state["results"], columns=RESULT_COLUMNS)
        with results_table:
            results_table.clear_output(wait=True)
            display(frame)

        csv_bytes = frame.to_csv(index=False).encode("utf-8")
        encoded_csv = base64.b64encode(csv_bytes).decode("ascii")
        filename = f"fruit_juice_results_{datetime.now():%Y%m%d_%H%M%S}.csv"
        download_area.value = (
            "<a download='"
            + escape(filename, quote=True)
            + "' href='data:text/csv;charset=utf-8;base64,"
            + encoded_csv
            + "' style='display:inline-block;padding:10px 14px;"
            "background:#1f6feb;color:white;border-radius:6px;"
            "text-decoration:none;font-weight:600'>Download results CSV</a>"
        )

    def render_calibration_results():
        if not state["calibration_results"]:
            calibration_table.clear_output()
            calibration_download.value = ""
            return

        frame = pd.DataFrame(
            state["calibration_results"], columns=CALIBRATION_COLUMNS
        )
        with calibration_table:
            calibration_table.clear_output(wait=True)
            display(frame)

        csv_bytes = frame.to_csv(index=False).encode("utf-8")
        encoded_csv = base64.b64encode(csv_bytes).decode("ascii")
        filename = f"juice_calibration_data_{datetime.now():%Y%m%d_%H%M%S}.csv"
        calibration_download.value = (
            "<a download='"
            + escape(filename, quote=True)
            + "' href='data:text/csv;charset=utf-8;base64,"
            + encoded_csv
            + "' style='display:inline-block;padding:10px 14px;"
            "background:#1f6feb;color:white;border-radius:6px;"
            "text-decoration:none;font-weight:600'>Download calibration CSV</a>"
        )

    def show_result(record, prediction):
        items = [
            f"<tr><th>Sample</th><td>{escape(record['sample_name'])}</td></tr>",
        ]
        if identify_checkbox.value:
            if prediction["juice_type"] is None:
                type_label = "Cannot determine juice type (confidence below 70%)"
            else:
                type_label = prediction["juice_type"]
            items.append(
                f"<tr><th>Juice type</th><td>{escape(type_label)}</td></tr>"
            )
            if prediction["juice_type_confidence"] is not None:
                items.append(
                    "<tr><th>Temperature-scaled score</th><td>"
                    f"{prediction['juice_type_confidence']:.1%}</td></tr>"
                )

        if concentration_checkbox.value:
            if prediction["concentration_status"] == "cannot calculate concentration":
                concentration_label = "cannot calculate concentration"
            elif prediction["dilution_fraction"] is None:
                concentration_label = "Cannot determine concentration"
            elif prediction["concentration_status"] == "estimated":
                concentration_label = (
                    f"{prediction['dilution_fraction'] * 100:.2f}% juice fraction"
                )
            else:
                concentration_label = (
                    f"{prediction['dilution_fraction'] * 100:.2f}% juice fraction"
                )
            items.append(
                "<tr><th>Concentration</th><td>"
                + escape(concentration_label)
                + "</td></tr>"
            )
            interval = prediction["concentration_interval_90"]
            if interval is not None:
                lower, upper, uncertainty = interval
                items.append(
                    "<tr><th>90% concentration interval</th><td>"
                    f"{lower:.2f}%–{upper:.2f}%"
                    f" (±{uncertainty:.2f} percentage points)</td></tr>"
                )

        result_area.children = (
            widgets.HTML(
                "<h3>Analysis result</h3>"
                "<table style='border-collapse:collapse;width:100%;max-width:760px;"
                "overflow-wrap:anywhere'>"
                + "".join(items)
                + "</table>"
                "<p style='color:#526477'>LDA results use the saved temperature-scaled "
                "score; a score of at least 70% is required. Concentration uses the "
                "cubic model's bootstrap 90% interval; estimates are suppressed when "
                "the conservative interval radius exceeds 20% of the estimate.</p>"
                "<p style='color:#526477'>Status: "
                + escape(prediction["juice_type_status"])
                + "; "
                + escape(prediction["concentration_status"])
                + ".</p>"
            ),
        )

    def validate_form():
        if not identify_checkbox.value and not concentration_checkbox.value:
            raise ValueError("Select at least one analysis output.")
        if not sample_name.value.strip():
            raise ValueError("Enter a sample name.")
        if identify_checkbox.value and not concentration_checkbox.value:
            fraction = known_concentration.value / 100
            if not np.isfinite(fraction) or not 0 < fraction <= 1:
                raise ValueError("Known concentration must be greater than 0% and at most 100%.")
            return {
                "identify_type": True,
                "estimate_concentration": False,
                "known_dilution_fraction": fraction,
            }
        if concentration_checkbox.value and not identify_checkbox.value:
            return {
                "identify_type": False,
                "estimate_concentration": True,
                "known_juice_type": known_type.value,
            }
        if concentration_known.value:
            fraction = known_concentration.value / 100
            if not np.isfinite(fraction) or not 0 < fraction <= 1:
                raise ValueError("Known concentration must be greater than 0% and at most 100%.")
            return {
                "identify_type": True,
                "estimate_concentration": True,
                "known_dilution_fraction": fraction,
            }
        return {
            "identify_type": True,
            "estimate_concentration": True,
        }

    def choose_mode(mode):
        state["mode"] = mode
        mode_intro.layout.display = "none"
        mode_buttons.layout.display = "none"
        connection_panel.layout.display = ""
        analysis_panel.layout.display = "" if mode == "analysis" else "none"
        calibration_panel.layout.display = "" if mode == "calibration" else "none"
        analysis_results_panel.layout.display = "" if mode == "analysis" else "none"
        calibration_results_panel.layout.display = "" if mode == "calibration" else "none"
        mode_change_button.layout.display = ""
        result_area.children = ()
        set_status(
            "Analysis mode selected."
            if mode == "analysis"
            else "Calibration collection mode selected."
        )

    def choose_analyse_mode(_):
        choose_mode("analysis")

    def choose_calibration_mode(_):
        choose_mode("calibration")

    def choose_another_mode(_):
        state["mode"] = None
        mode_intro.layout.display = ""
        mode_buttons.layout.display = ""
        connection_panel.layout.display = "none"
        analysis_panel.layout.display = "none"
        calibration_panel.layout.display = "none"
        analysis_results_panel.layout.display = "none"
        calibration_results_panel.layout.display = "none"
        mode_change_button.layout.display = "none"
        result_area.children = ()
        set_status("Choose a collection mode.")

    def start_collection(mode):
        if state["serial_reader"] is None:
            set_status("Connect to the spectrometer before collecting readings.", "#b42318")
            return
        if mode == "analysis":
            try:
                options = validate_form()
            except ValueError as error:
                set_status(str(error), "#b42318")
                return
            current_sample_name = sample_name.value.strip()
            input_widgets = [
                identify_checkbox,
                concentration_checkbox,
                known_type,
                concentration_known,
                known_concentration,
                sample_name,
            ]
            active_button = measure_button
        else:
            current_sample_name = calibration_sample_name.value.strip()
            if not current_sample_name:
                set_status("Enter a calibration sample name.", "#b42318")
                return
            if calibration_juice_type.value not in JUICE_TYPES:
                set_status("Select a juice type for this calibration sample.", "#b42318")
                return
            try:
                concentration_percent = float(calibration_concentration.value)
            except ValueError:
                set_status("Enter the known juice concentration as a percentage.", "#b42318")
                return
            if (
                not np.isfinite(concentration_percent)
                or not 0 <= concentration_percent <= 100
            ):
                set_status("Juice concentration must be between 0 and 100%.", "#b42318")
                return
            metadata = {
                "sample_name": current_sample_name,
                "juice_type": calibration_juice_type.value,
                "juice_concentration": concentration_percent,
            }
            input_widgets = [
                calibration_sample_name,
                calibration_juice_type,
                calibration_concentration,
            ]
            active_button = calibration_measure_button

        active_button.disabled = True
        mode_change_button.disabled = True
        disconnect_button.disabled = True
        connect_button.disabled = True
        refresh_ports_button.disabled = True
        ports.disabled = True
        for control in input_widgets:
            control.disabled = True
        set_status("Collecting three dark/light readings. Keep the sample in place.")

        async def collect_and_process():
            reader = state["serial_reader"]
            try:
                reader.begin_collection()
                event_loop = asyncio.get_running_loop()

                def report_progress(reading_state, count):
                    event_loop.call_soon_threadsafe(
                        set_status,
                        f"{reading_state.title()} reading {count}/{REQUIRED_ROUNDS} complete.",
                    )

                corrected_channels = await asyncio.to_thread(
                    collect_three_each,
                    reader,
                    on_progress=report_progress,
                )
                measured_at = datetime.now()
                if mode == "calibration":
                    record = {
                        "Date": measured_at.strftime("%Y-%m-%d"),
                        "Time": measured_at.strftime("%H:%M:%S"),
                        "Sample name": metadata["sample_name"],
                        "Juice type": metadata["juice_type"],
                        "Juice concentration": metadata["juice_concentration"],
                        **{
                            channel: corrected_channels[channel]
                            for channel in (f"F{i}" for i in range(1, 9))
                        },
                    }
                    state["calibration_results"].append(record)
                    render_calibration_results()
                    set_status("Calibration measurement added to the calibration table.")
                    calibration_sample_name.value = ""
                    calibration_juice_type.value = None
                    calibration_concentration.value = ""
                else:
                    prediction = analyse_reading(
                        corrected_channels, options, lda_bundle, regression_bundle
                    )
                    record = {
                        "measurement_date": measured_at.strftime("%Y-%m-%d"),
                        "measurement_time": measured_at.strftime("%H:%M:%S"),
                        "sample_name": current_sample_name,
                        **prediction,
                        **corrected_channels,
                    }
                    state["results"].append(record)
                    render_results()
                    show_result(record, prediction)
                    set_status("Measurement and analysis finished.")
                    sample_name.value = ""
            except (
                TimeoutError,
                RuntimeError,
                ValueError,
                serial.SerialException,
                OSError,
            ) as error:
                set_status(f"Measurement or analysis failed: {error}", "#b42318")
            finally:
                reader.end_collection()
                disconnect_button.disabled = state["serial_reader"] is None
                measure_button.disabled = state["serial_reader"] is None
                calibration_measure_button.disabled = state["serial_reader"] is None
                mode_change_button.disabled = False
                connect_button.disabled = False
                refresh_ports_button.disabled = False
                ports.disabled = False
                for control in input_widgets:
                    control.disabled = False

        asyncio.get_running_loop().create_task(collect_and_process())

    def measure(_):
        start_collection("analysis")

    def measure_calibration(_):
        start_collection("calibration")

    refresh_ports_button.on_click(refresh_ports)
    connect_button.on_click(connect)
    disconnect_button.on_click(disconnect)
    analyze_button.on_click(choose_analyse_mode)
    calibration_mode_button.on_click(choose_calibration_mode)
    mode_change_button.on_click(choose_another_mode)
    measure_button.on_click(measure)
    calibration_measure_button.on_click(measure_calibration)
    refresh_ports()

    app = widgets.VBox(
        [
            widgets.HTML(
                "<style>"
                ".juice-app .widget-label{white-space:normal!important;"
                "overflow:visible!important;text-overflow:clip!important;}"
                ".juice-app label{white-space:normal!important;"
                "overflow:visible!important;text-overflow:clip!important;}"
                ".juice-app button{white-space:normal!important;"
                "height:auto!important;min-height:42px;}"
                ".juice-app .widget-inline-hbox{flex-wrap:wrap;}"
                "</style>"
            ),
            header,
            widgets.HTML(
                "<p style='white-space:normal;overflow-wrap:anywhere'>"
                "For each sample, the instrument collects three light and three dark "
                "readings. The dark mean is subtracted from the light mean for each "
                "sensor channel.</p>"
            ),
            mode_intro,
            mode_buttons,
            mode_change_button,
            connection_panel,
            analysis_panel,
            calibration_panel,
            status,
            result_area,
            analysis_results_panel,
            calibration_results_panel,
        ],
        layout=widgets.Layout(
            max_width="1100px",
            width="100%",
            padding="24px",
            gap="12px",
        ),
    )
    app.add_class("juice-app")
    return app
