#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fawkes GUI Launcher - Standalone GUI that doesn't require TensorFlow to start.
"""

import os
import sys
import subprocess
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
from pathlib import Path


class ToolTip:
    """Create a tooltip for a given widget."""

    def __init__(self, widget, text):
        self.widget = widget
        self.text = text
        self.tooltip = None
        self.widget.bind("<Enter>", self.show)
        self.widget.bind("<Leave>", self.hide)

    def show(self, event=None):
        x, y, _, _ = self.widget.bbox("insert") if hasattr(self.widget, 'bbox') else (0, 0, 0, 0)
        x += self.widget.winfo_rootx() + 25
        y += self.widget.winfo_rooty() + 25

        self.tooltip = tk.Toplevel(self.widget)
        self.tooltip.wm_overrideredirect(True)
        self.tooltip.wm_geometry(f"+{x}+{y}")

        label = tk.Label(self.tooltip, text=self.text, justify='left',
                        background="#ffffcc", relief='solid', borderwidth=1,
                        font=("Helvetica", 10), padx=8, pady=6, wraplength=350)
        label.pack()

    def hide(self, event=None):
        if self.tooltip:
            self.tooltip.destroy()
            self.tooltip = None


def create_info_button(parent, info_text, title="Info"):
    """Create an info button that shows a popup dialog."""
    def show_info():
        messagebox.showinfo(title, info_text)

    btn = ttk.Button(parent, text="?", width=2, command=show_info)
    return btn


class FawkesGUI:
    """Main GUI application for Fawkes."""

    # Explanation texts
    MODE_EXPLANATIONS = {
        "low": "Low Protection\n\nFastest processing, minimal perturbation.\nGood for: Quick tests\nProtection level: Basic",
        "mid": "Medium Protection\n\nBalanced speed and protection.\nGood for: General use\nProtection level: Moderate",
        "high": "High Protection\n\nStronger perturbations, slower processing.\nGood for: Important photos\nProtection level: Strong",
        "platform": "Platform Mode (Recommended)\n\nOptimized to bypass dating app detection:\n• Hash bypass (dHash/pHash/PDQ)\n• JPEG compression resistant\n• Anti-AI detection\n• Metadata randomization\n\nGood for: Hinge, Tinder, Bumble\nProtection level: Maximum compatibility",
        "max": "Maximum Protection\n\nMost aggressive protection settings.\nMay have slightly visible artifacts.\n\nGood for: Maximum privacy\nProtection level: Highest"
    }

    ANTI_DETECTION_EXPLANATIONS = {
        "none": "No Anti-AI Detection\n\nNo additional processing to evade AI detectors.\nFaster processing but may be flagged by\nAI-generated image detection systems.",
        "low": "Low Anti-AI Detection\n\nSubtle camera-like artifacts added:\n• Light sensor noise\n• Minimal vignetting\n\nBarely noticeable, basic evasion.",
        "medium": "Medium Anti-AI Detection (Recommended)\n\nRealistic camera artifacts added:\n• Sensor noise (shot + read noise)\n• Lens vignetting\n• Chromatic aberration\n• Film grain\n\nEvades most AI detection like Reality Defender.",
        "high": "High Anti-AI Detection\n\nStrong camera simulation:\n• Heavy sensor noise\n• Strong vignetting\n• Chromatic aberration\n• Film grain\n• CFA demosaicing artifacts\n• JPEG block artifacts\n\nBest evasion but slightly more visible."
    }

    METADATA_EXPLANATIONS = {
        "none": "Keep Original Metadata\n\nPreserves all original EXIF data including:\n• Camera model\n• Date/time taken\n• GPS location (if present)\n• Software used\n\n⚠️ May reveal editing software was used.",
        "strip": "Strip All Metadata\n\nRemoves ALL metadata from the image.\nMakes it look like a social media download\n(Instagram, Twitter, etc. strip metadata).\n\nNo camera info, no dates, no location.\nCleanest option for privacy.",
        "randomize": "Randomize Metadata (Recommended)\n\nReplaces metadata with realistic fake data:\n• Random phone camera (iPhone, Samsung, etc.)\n• Recent random date/time\n• Proper camera settings\n• No GPS data\n\nMakes photo look freshly taken from a phone."
    }

    def __init__(self, root):
        self.root = root
        self.root.title("Fawkes - Photo Privacy Protection")
        self.root.geometry("800x800")
        self.root.resizable(True, True)

        # Variables
        self.input_path = tk.StringVar()
        self.output_path = tk.StringVar()
        self.is_folder = tk.BooleanVar(value=True)
        self.mode = tk.StringVar(value="platform")
        self.output_format = tk.StringVar(value="png")
        self.phone_type = tk.StringVar(value="random")
        self.metadata_option = tk.StringVar(value="randomize")
        self.anti_detection = tk.StringVar(value="medium")
        self.is_running = False
        self.process = None
        self.selected_files = []

        self._create_widgets()

    def _create_widgets(self):
        """Create all GUI widgets."""
        # Main container with padding
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky="nsew")

        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)

        row = 0

        # Title
        title_label = ttk.Label(main_frame, text="Fawkes Photo Protection",
                                font=("Helvetica", 18, "bold"))
        title_label.grid(row=row, column=0, columnspan=3, pady=(0, 5))
        row += 1

        subtitle = ttk.Label(main_frame,
                            text="Protect your photos against facial recognition & platform detection",
                            font=("Helvetica", 10))
        subtitle.grid(row=row, column=0, columnspan=3, pady=(0, 10))
        row += 1

        # Separator
        ttk.Separator(main_frame, orient="horizontal").grid(
            row=row, column=0, columnspan=3, sticky="ew", pady=5)
        row += 1

        # Input Selection
        ttk.Label(main_frame, text="Select Images:",
                 font=("Helvetica", 11, "bold")).grid(row=row, column=0, sticky="w", pady=5)
        row += 1

        # Selection type radio buttons
        select_frame = ttk.Frame(main_frame)
        select_frame.grid(row=row, column=0, columnspan=3, sticky="w", pady=(0, 5))

        ttk.Radiobutton(select_frame, text="Select Folder",
                       variable=self.is_folder, value=True).grid(row=0, column=0, padx=(0, 15))
        ttk.Radiobutton(select_frame, text="Select Individual Files",
                       variable=self.is_folder, value=False).grid(row=0, column=1)
        row += 1

        # Path display and browse button
        dir_frame = ttk.Frame(main_frame)
        dir_frame.grid(row=row, column=0, columnspan=3, sticky="ew", pady=(0, 5))
        dir_frame.columnconfigure(0, weight=1)

        self.path_entry = ttk.Entry(dir_frame, textvariable=self.input_path, width=50)
        self.path_entry.grid(row=0, column=0, sticky="ew", padx=(0, 5))

        ttk.Button(dir_frame, text="Browse...", command=self._browse).grid(row=0, column=1)
        row += 1

        # File count label
        self.file_count_var = tk.StringVar(value="No files selected")
        ttk.Label(main_frame, textvariable=self.file_count_var,
                 foreground="gray").grid(row=row, column=0, columnspan=3, sticky="w")
        row += 1

        # Output folder selection
        ttk.Label(main_frame, text="Output Folder:",
                 font=("Helvetica", 11, "bold")).grid(row=row, column=0, sticky="w", pady=(10, 5))
        row += 1

        out_frame = ttk.Frame(main_frame)
        out_frame.grid(row=row, column=0, columnspan=3, sticky="ew", pady=(0, 5))
        out_frame.columnconfigure(0, weight=1)

        self.output_entry = ttk.Entry(out_frame, textvariable=self.output_path, width=50)
        self.output_entry.grid(row=0, column=0, sticky="ew", padx=(0, 5))

        ttk.Button(out_frame, text="Browse...", command=self._browse_output).grid(row=0, column=1)
        row += 1

        ttk.Label(main_frame, text="Protected photos will be saved here (required)",
                 foreground="gray").grid(row=row, column=0, columnspan=3, sticky="w")
        row += 1

        # Separator
        ttk.Separator(main_frame, orient="horizontal").grid(
            row=row, column=0, columnspan=3, sticky="ew", pady=10)
        row += 1

        # ===== Protection Settings Frame =====
        settings_header = ttk.Frame(main_frame)
        settings_header.grid(row=row, column=0, columnspan=3, sticky="w", pady=(5, 5))
        ttk.Label(settings_header, text="Protection Settings",
                 font=("Helvetica", 11, "bold")).grid(row=0, column=0)
        info_btn = create_info_button(settings_header,
            "Protection settings control how aggressively Fawkes\nmodifies your photos to prevent facial recognition.\n\nHigher protection = better privacy but slightly more visible changes.")
        info_btn.grid(row=0, column=1, padx=(5, 0))
        row += 1

        settings_frame = ttk.LabelFrame(main_frame, text="", padding="10")
        settings_frame.grid(row=row, column=0, columnspan=3, sticky="ew", pady=(0, 10))
        settings_frame.columnconfigure(1, weight=1)
        row += 1

        # Protection Mode with info
        mode_row = ttk.Frame(settings_frame)
        mode_row.grid(row=0, column=0, columnspan=3, sticky="w", pady=3)

        ttk.Label(mode_row, text="Protection Mode:").grid(row=0, column=0, sticky="w")
        mode_combo = ttk.Combobox(mode_row, textvariable=self.mode,
                                  values=["low", "mid", "high", "platform", "max"],
                                  state="readonly", width=15)
        mode_combo.grid(row=0, column=1, padx=5)
        mode_combo.bind("<<ComboboxSelected>>", self._update_mode_info)

        self.mode_info_btn = create_info_button(mode_row, self.MODE_EXPLANATIONS["platform"])
        self.mode_info_btn.grid(row=0, column=2, padx=(0, 10))

        self.mode_desc = ttk.Label(mode_row, text="(bypasses dating app detection)", foreground="gray")
        self.mode_desc.grid(row=0, column=3, sticky="w")

        # Output Format
        ttk.Label(settings_frame, text="Output Format:").grid(row=1, column=0, sticky="w", pady=3)
        format_frame = ttk.Frame(settings_frame)
        format_frame.grid(row=1, column=1, columnspan=2, sticky="w", pady=3)
        format_combo = ttk.Combobox(format_frame, textvariable=self.output_format,
                                    values=["png", "jpeg"], state="readonly", width=15)
        format_combo.grid(row=0, column=0)
        format_info = create_info_button(format_frame,
            "Output Format\n\nPNG: Lossless, larger files, best quality\nJPEG: Smaller files, slight quality loss\n\nRecommended: PNG for best protection preservation")
        format_info.grid(row=0, column=1, padx=5)

        # ===== Anti-AI Detection =====
        anti_row = ttk.Frame(settings_frame)
        anti_row.grid(row=2, column=0, columnspan=3, sticky="w", pady=3)

        ttk.Label(anti_row, text="Anti-AI Detection:").grid(row=0, column=0, sticky="w")
        anti_combo = ttk.Combobox(anti_row, textvariable=self.anti_detection,
                                  values=["none", "low", "medium", "high"],
                                  state="readonly", width=15)
        anti_combo.grid(row=0, column=1, padx=5)
        anti_combo.bind("<<ComboboxSelected>>", self._update_anti_info)

        self.anti_info_btn = create_info_button(anti_row, self.ANTI_DETECTION_EXPLANATIONS["medium"])
        self.anti_info_btn.grid(row=0, column=2, padx=(0, 10))

        self.anti_desc = ttk.Label(anti_row, text="(evades Reality Defender)", foreground="gray")
        self.anti_desc.grid(row=0, column=3, sticky="w")

        # ===== Metadata Settings Frame =====
        metadata_header = ttk.Frame(main_frame)
        metadata_header.grid(row=row, column=0, columnspan=3, sticky="w", pady=(10, 5))
        ttk.Label(metadata_header, text="Metadata Settings",
                 font=("Helvetica", 11, "bold")).grid(row=0, column=0)
        meta_header_info = create_info_button(metadata_header,
            "EXIF Metadata\n\nPhotos contain hidden data like:\n• Camera model used\n• Date and time taken\n• GPS location\n• Software used to edit\n\nPlatforms may analyze this to detect edited photos.")
        meta_header_info.grid(row=0, column=1, padx=(5, 0))
        row += 1

        metadata_frame = ttk.LabelFrame(main_frame, text="", padding="10")
        metadata_frame.grid(row=row, column=0, columnspan=3, sticky="ew", pady=(0, 10))
        metadata_frame.columnconfigure(1, weight=1)
        row += 1

        # Metadata options with info buttons
        meta_none_row = ttk.Frame(metadata_frame)
        meta_none_row.grid(row=0, column=0, columnspan=3, sticky="w", pady=2)
        ttk.Radiobutton(meta_none_row, text="Keep original metadata",
                       variable=self.metadata_option, value="none").grid(row=0, column=0)
        create_info_button(meta_none_row, self.METADATA_EXPLANATIONS["none"]).grid(row=0, column=1, padx=5)

        meta_strip_row = ttk.Frame(metadata_frame)
        meta_strip_row.grid(row=1, column=0, columnspan=3, sticky="w", pady=2)
        ttk.Radiobutton(meta_strip_row, text="Strip all metadata (like social media download)",
                       variable=self.metadata_option, value="strip").grid(row=0, column=0)
        create_info_button(meta_strip_row, self.METADATA_EXPLANATIONS["strip"]).grid(row=0, column=1, padx=5)

        meta_rand_row = ttk.Frame(metadata_frame)
        meta_rand_row.grid(row=2, column=0, columnspan=3, sticky="w", pady=2)
        ttk.Radiobutton(meta_rand_row, text="Randomize metadata (fake camera phone data)",
                       variable=self.metadata_option, value="randomize").grid(row=0, column=0)
        create_info_button(meta_rand_row, self.METADATA_EXPLANATIONS["randomize"]).grid(row=0, column=1, padx=5)

        # Phone Type
        phone_frame = ttk.Frame(metadata_frame)
        phone_frame.grid(row=3, column=0, columnspan=3, sticky="w", pady=(5, 0), padx=(20, 0))

        ttk.Label(phone_frame, text="Phone Type:").grid(row=0, column=0, sticky="w")
        phone_combo = ttk.Combobox(phone_frame, textvariable=self.phone_type,
                                   values=["random", "iphone", "samsung", "google", "oneplus"],
                                   state="readonly", width=15)
        phone_combo.grid(row=0, column=1, sticky="w", padx=5)
        create_info_button(phone_frame,
            "Phone Type for Fake Metadata\n\n• Random: Randomly picks a phone brand\n• iPhone: iPhone 12-15 Pro models\n• Samsung: Galaxy S21-S24 Ultra\n• Google: Pixel 6-8 Pro\n• OnePlus: OnePlus 10-12\n\nMetadata will match real camera specs.").grid(row=0, column=2, padx=5)

        # ===== Progress section =====
        progress_label = ttk.Label(main_frame, text="Progress",
                                   font=("Helvetica", 11, "bold"))
        progress_label.grid(row=row, column=0, sticky="w", pady=(10, 5))
        row += 1

        self.progress = ttk.Progressbar(main_frame, mode="indeterminate", length=400)
        self.progress.grid(row=row, column=0, columnspan=3, sticky="ew", pady=(0, 5))
        row += 1

        self.status_var = tk.StringVar(value="Ready")
        self.status_label = ttk.Label(main_frame, textvariable=self.status_var, foreground="gray")
        self.status_label.grid(row=row, column=0, columnspan=3, sticky="w")
        row += 1

        # Log output
        log_label = ttk.Label(main_frame, text="Log Output", font=("Helvetica", 11, "bold"))
        log_label.grid(row=row, column=0, sticky="w", pady=(10, 5))
        row += 1

        self.log_text = scrolledtext.ScrolledText(main_frame, height=8, width=70,
                                                   state="disabled", font=("Courier", 10))
        self.log_text.grid(row=row, column=0, columnspan=3, sticky="nsew", pady=(0, 10))
        main_frame.rowconfigure(row, weight=1)
        row += 1

        # Buttons
        button_frame = ttk.Frame(main_frame)
        button_frame.grid(row=row, column=0, columnspan=3, pady=10)

        self.protect_btn = ttk.Button(button_frame, text="🛡️ Protect Photos", command=self._run_protection)
        self.protect_btn.grid(row=0, column=0, padx=5)

        ttk.Button(button_frame, text="📁 Open Output Folder", command=self._open_output).grid(row=0, column=1, padx=5)
        ttk.Button(button_frame, text="🗑️ Clear Log", command=self._clear_log).grid(row=0, column=2, padx=5)

        self.stop_btn = ttk.Button(button_frame, text="⏹️ Stop", command=self._stop_protection, state="disabled")
        self.stop_btn.grid(row=0, column=3, padx=5)

    def _update_mode_info(self, event=None):
        """Update mode description label."""
        mode = self.mode.get()
        descriptions = {
            "low": "(basic protection, fast)",
            "mid": "(balanced protection)",
            "high": "(strong protection)",
            "platform": "(bypasses dating app detection)",
            "max": "(maximum protection)"
        }
        self.mode_desc.config(text=descriptions.get(mode, ""))

    def _update_anti_info(self, event=None):
        """Update anti-detection description label."""
        level = self.anti_detection.get()
        descriptions = {
            "none": "(no evasion)",
            "low": "(subtle evasion)",
            "medium": "(evades Reality Defender)",
            "high": "(maximum evasion)"
        }
        self.anti_desc.config(text=descriptions.get(level, ""))

    def _browse(self):
        """Open file/directory browser."""
        if self.is_folder.get():
            directory = filedialog.askdirectory(title="Select folder containing images")
            if directory:
                self.input_path.set(directory)
                self.selected_files = []
                self._log(f"Selected folder: {directory}")
                image_count = self._count_images_in_folder(directory)
                self.file_count_var.set(f"{image_count} image(s) found in folder")
        else:
            filetypes = [
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff *.webp"),
                ("JPEG files", "*.jpg *.jpeg"),
                ("PNG files", "*.png"),
                ("All files", "*.*")
            ]
            files = filedialog.askopenfilenames(title="Select image files", filetypes=filetypes)
            if files:
                self.selected_files = list(files)
                if len(files) == 1:
                    self.input_path.set(files[0])
                else:
                    self.input_path.set(f"{len(files)} files selected")
                self._log(f"Selected {len(files)} file(s):")
                for f in files[:5]:
                    self._log(f"  - {os.path.basename(f)}")
                if len(files) > 5:
                    self._log(f"  ... and {len(files) - 5} more")
                self.file_count_var.set(f"{len(files)} image(s) selected")

    def _browse_output(self):
        """Open output directory browser."""
        directory = filedialog.askdirectory(title="Select output folder for protected images")
        if directory:
            self.output_path.set(directory)
            self._log(f"Output folder: {directory}")

    def _count_images_in_folder(self, directory):
        """Count image files in directory."""
        extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
        count = 0
        try:
            for f in os.listdir(directory):
                if os.path.splitext(f.lower())[1] in extensions:
                    if "_cloaked" not in f:
                        count += 1
        except:
            pass
        return count

    def _log(self, message):
        """Add message to log."""
        self.log_text.config(state="normal")
        self.log_text.insert(tk.END, message + "\n")
        self.log_text.see(tk.END)
        self.log_text.config(state="disabled")
        self.root.update_idletasks()

    def _clear_log(self):
        """Clear log output."""
        self.log_text.config(state="normal")
        self.log_text.delete(1.0, tk.END)
        self.log_text.config(state="disabled")

    def _open_output(self):
        """Open output folder in file manager."""
        directory = self.output_path.get()
        if not directory:
            if self.selected_files:
                directory = os.path.dirname(self.selected_files[0])
            else:
                directory = self.input_path.get()

        if directory and os.path.isdir(directory):
            if sys.platform == "darwin":
                subprocess.run(["open", directory])
            elif sys.platform == "win32":
                subprocess.run(["explorer", directory])
            else:
                subprocess.run(["xdg-open", directory])
        else:
            messagebox.showwarning("Warning", "Please select a valid output folder first.")

    def _stop_protection(self):
        """Stop the running protection process."""
        if self.process:
            self.process.terminate()
            self._log("\n⏹️ Protection stopped by user.")

    def _get_image_files(self):
        """Get list of image files to process."""
        if self.selected_files:
            return self.selected_files

        directory = self.input_path.get()
        if not directory or not os.path.isdir(directory):
            return []

        extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
        files = []
        for f in os.listdir(directory):
            full_path = os.path.join(directory, f)
            if os.path.isfile(full_path):
                if os.path.splitext(f.lower())[1] in extensions:
                    if "_cloaked" not in f:
                        files.append(full_path)
        return files

    def _run_protection(self):
        """Run the protection process in a separate thread."""
        if self.is_running:
            messagebox.showinfo("Info", "Protection is already running.")
            return

        image_files = self._get_image_files()
        if not image_files:
            messagebox.showerror("Error", "No images selected or found.")
            return

        output_dir = self.output_path.get()
        if not output_dir:
            messagebox.showerror("Error", "Please select an output folder for protected images.")
            return

        if not os.path.isdir(output_dir):
            try:
                os.makedirs(output_dir)
            except Exception as e:
                messagebox.showerror("Error", f"Could not create output folder: {e}")
                return

        self.is_running = True
        self.protect_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.progress.start(10)
        self.status_var.set("Processing...")

        thread = threading.Thread(target=self._protection_thread, daemon=True)
        thread.start()

    def _protection_thread(self):
        """Background thread for running protection."""
        try:
            self._log("\n" + "="*50)
            self._log("🛡️ Starting Fawkes protection...")
            self._log("="*50)

            mode = self.mode.get()
            image_files = self._get_image_files()

            self._log(f"Mode: {mode}")
            self._log(f"Format: {self.output_format.get()}")
            self._log(f"Anti-detection: {self.anti_detection.get()}")
            self._log(f"Metadata: {self.metadata_option.get()}")
            if self.metadata_option.get() == "randomize":
                self._log(f"Phone type: {self.phone_type.get()}")
            self._log(f"Processing {len(image_files)} image(s)")

            if self.selected_files:
                work_dir = os.path.dirname(self.selected_files[0])
            else:
                work_dir = self.input_path.get()

            output_dir = self.output_path.get()

            cmd = [
                sys.executable, "-m", "fawkes.protection",
                "-d", work_dir,
                "--output-dir", output_dir,
                "-m", mode,
                "--format", self.output_format.get(),
                "--anti-detection", self.anti_detection.get(),
            ]

            if self.metadata_option.get() == "randomize":
                cmd.append("--randomize-metadata")
                cmd.extend(["--metadata-phone-type", self.phone_type.get()])
            elif self.metadata_option.get() == "strip":
                cmd.append("--strip-metadata")

            cmd.append("--debug")

            self._log(f"\n📋 Command: {' '.join(cmd)}")
            self._log("\n" + "-"*50)

            # Working directory should be parent of fawkes package
            script_dir = os.path.dirname(os.path.abspath(__file__))
            # fawkes_gui.py is in /Users/.../fawkes/ alongside the fawkes/ package
            # So script_dir is already the correct working directory

            self.process = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, cwd=script_dir
            )

            for line in iter(self.process.stdout.readline, ''):
                if line:
                    self._log(line.rstrip())

            self.process.wait()

            if self.process.returncode == 0:
                self._log("\n" + "="*50)
                self._log("✅ Protection completed successfully!")
                self._log("="*50)
                self._log(f"\nProtected images saved with '_cloaked' suffix")
                self.root.after(0, lambda: messagebox.showinfo(
                    "Success", "Photo protection completed!\n\nProtected images saved with '_cloaked' suffix."))
            else:
                self._log(f"\n❌ Process exited with code {self.process.returncode}")

        except Exception as e:
            self._log(f"\n❌ Error: {str(e)}")
            import traceback
            self._log(traceback.format_exc())
            self.root.after(0, lambda: messagebox.showerror("Error", f"An error occurred:\n{str(e)}"))

        finally:
            self.is_running = False
            self.process = None
            self.root.after(0, self._protection_finished)

    def _protection_finished(self):
        """Called when protection is complete."""
        self.progress.stop()
        self.protect_btn.config(state="normal")
        self.stop_btn.config(state="disabled")
        self.status_var.set("Ready")


def main():
    """Launch the GUI application."""
    root = tk.Tk()

    try:
        style = ttk.Style()
        if sys.platform == "darwin":
            style.theme_use("aqua")
        elif sys.platform == "win32":
            style.theme_use("vista")
        else:
            style.theme_use("clam")
    except:
        pass

    app = FawkesGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
