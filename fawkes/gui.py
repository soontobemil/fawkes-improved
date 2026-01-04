#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Date    : 2024
# @Author  : Privacy Research
# @Description : GUI for Fawkes privacy protection tool

"""
Fawkes GUI - Graphical interface for photo privacy protection.

This provides a user-friendly interface for the Fawkes command-line tool,
making it easy to protect photos against facial recognition systems.
"""

import os
import sys
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
from pathlib import Path


class FawkesGUI:
    """Main GUI application for Fawkes."""

    def __init__(self, root):
        self.root = root
        self.root.title("Fawkes - Photo Privacy Protection")
        self.root.geometry("700x650")
        self.root.resizable(True, True)

        # Variables
        self.input_dir = tk.StringVar()
        self.mode = tk.StringVar(value="platform")
        self.output_format = tk.StringVar(value="png")
        self.phone_type = tk.StringVar(value="random")
        self.randomize_metadata = tk.BooleanVar(value=True)
        self.anti_detection = tk.StringVar(value="medium")
        self.is_running = False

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
        title_label.grid(row=row, column=0, columnspan=3, pady=(0, 10))
        row += 1

        subtitle = ttk.Label(main_frame,
                            text="Protect your photos against facial recognition & platform detection",
                            font=("Helvetica", 10))
        subtitle.grid(row=row, column=0, columnspan=3, pady=(0, 15))
        row += 1

        # Separator
        ttk.Separator(main_frame, orient="horizontal").grid(
            row=row, column=0, columnspan=3, sticky="ew", pady=5)
        row += 1

        # Input Directory
        ttk.Label(main_frame, text="Image Folder:",
                 font=("Helvetica", 11, "bold")).grid(row=row, column=0, sticky="w", pady=5)
        row += 1

        dir_frame = ttk.Frame(main_frame)
        dir_frame.grid(row=row, column=0, columnspan=3, sticky="ew", pady=(0, 10))
        dir_frame.columnconfigure(0, weight=1)

        self.dir_entry = ttk.Entry(dir_frame, textvariable=self.input_dir, width=50)
        self.dir_entry.grid(row=0, column=0, sticky="ew", padx=(0, 5))

        ttk.Button(dir_frame, text="Browse...", command=self._browse_directory).grid(
            row=0, column=1)
        row += 1

        # Separator
        ttk.Separator(main_frame, orient="horizontal").grid(
            row=row, column=0, columnspan=3, sticky="ew", pady=10)
        row += 1

        # Protection Settings Frame
        settings_label = ttk.Label(main_frame, text="Protection Settings",
                                   font=("Helvetica", 11, "bold"))
        settings_label.grid(row=row, column=0, sticky="w", pady=(5, 10))
        row += 1

        settings_frame = ttk.LabelFrame(main_frame, text="", padding="10")
        settings_frame.grid(row=row, column=0, columnspan=3, sticky="ew", pady=(0, 10))
        settings_frame.columnconfigure(1, weight=1)
        row += 1

        # Protection Mode
        ttk.Label(settings_frame, text="Protection Mode:").grid(
            row=0, column=0, sticky="w", pady=3)
        mode_combo = ttk.Combobox(settings_frame, textvariable=self.mode,
                                  values=["low", "mid", "high", "platform", "max"],
                                  state="readonly", width=15)
        mode_combo.grid(row=0, column=1, sticky="w", pady=3, padx=5)

        mode_help = ttk.Label(settings_frame,
                             text="(platform = all bypass features enabled)",
                             foreground="gray")
        mode_help.grid(row=0, column=2, sticky="w", pady=3)

        # Output Format
        ttk.Label(settings_frame, text="Output Format:").grid(
            row=1, column=0, sticky="w", pady=3)
        format_combo = ttk.Combobox(settings_frame, textvariable=self.output_format,
                                    values=["png", "jpeg"],
                                    state="readonly", width=15)
        format_combo.grid(row=1, column=1, sticky="w", pady=3, padx=5)

        # Anti-AI Detection
        ttk.Label(settings_frame, text="Anti-AI Detection:").grid(
            row=2, column=0, sticky="w", pady=3)
        anti_combo = ttk.Combobox(settings_frame, textvariable=self.anti_detection,
                                  values=["none", "low", "medium", "high"],
                                  state="readonly", width=15)
        anti_combo.grid(row=2, column=1, sticky="w", pady=3, padx=5)

        anti_help = ttk.Label(settings_frame,
                             text="(evades Reality Defender)",
                             foreground="gray")
        anti_help.grid(row=2, column=2, sticky="w", pady=3)

        # Metadata Settings Frame
        metadata_label = ttk.Label(main_frame, text="Metadata Settings",
                                   font=("Helvetica", 11, "bold"))
        metadata_label.grid(row=row, column=0, sticky="w", pady=(10, 10))
        row += 1

        metadata_frame = ttk.LabelFrame(main_frame, text="", padding="10")
        metadata_frame.grid(row=row, column=0, columnspan=3, sticky="ew", pady=(0, 10))
        metadata_frame.columnconfigure(1, weight=1)
        row += 1

        # Randomize Metadata Checkbox
        meta_check = ttk.Checkbutton(metadata_frame, text="Randomize EXIF Metadata",
                                     variable=self.randomize_metadata)
        meta_check.grid(row=0, column=0, columnspan=2, sticky="w", pady=3)

        # Phone Type
        ttk.Label(metadata_frame, text="Phone Type:").grid(
            row=1, column=0, sticky="w", pady=3)
        phone_combo = ttk.Combobox(metadata_frame, textvariable=self.phone_type,
                                   values=["random", "iphone", "samsung", "google", "oneplus"],
                                   state="readonly", width=15)
        phone_combo.grid(row=1, column=1, sticky="w", pady=3, padx=5)

        phone_help = ttk.Label(metadata_frame,
                              text="(simulates camera phone metadata)",
                              foreground="gray")
        phone_help.grid(row=1, column=2, sticky="w", pady=3)

        # Progress section
        progress_label = ttk.Label(main_frame, text="Progress",
                                   font=("Helvetica", 11, "bold"))
        progress_label.grid(row=row, column=0, sticky="w", pady=(10, 5))
        row += 1

        # Progress bar
        self.progress = ttk.Progressbar(main_frame, mode="indeterminate", length=400)
        self.progress.grid(row=row, column=0, columnspan=3, sticky="ew", pady=(0, 5))
        row += 1

        # Status label
        self.status_var = tk.StringVar(value="Ready")
        self.status_label = ttk.Label(main_frame, textvariable=self.status_var,
                                      foreground="gray")
        self.status_label.grid(row=row, column=0, columnspan=3, sticky="w")
        row += 1

        # Log output
        log_label = ttk.Label(main_frame, text="Log Output",
                             font=("Helvetica", 11, "bold"))
        log_label.grid(row=row, column=0, sticky="w", pady=(15, 5))
        row += 1

        self.log_text = scrolledtext.ScrolledText(main_frame, height=10, width=70,
                                                   state="disabled",
                                                   font=("Courier", 10))
        self.log_text.grid(row=row, column=0, columnspan=3, sticky="nsew", pady=(0, 10))
        main_frame.rowconfigure(row, weight=1)
        row += 1

        # Buttons
        button_frame = ttk.Frame(main_frame)
        button_frame.grid(row=row, column=0, columnspan=3, pady=10)

        self.protect_btn = ttk.Button(button_frame, text="Protect Photos",
                                      command=self._run_protection,
                                      style="Accent.TButton")
        self.protect_btn.grid(row=0, column=0, padx=5)

        ttk.Button(button_frame, text="Open Output Folder",
                  command=self._open_output).grid(row=0, column=1, padx=5)

        ttk.Button(button_frame, text="Clear Log",
                  command=self._clear_log).grid(row=0, column=2, padx=5)

    def _browse_directory(self):
        """Open directory browser."""
        directory = filedialog.askdirectory(title="Select folder containing images")
        if directory:
            self.input_dir.set(directory)
            self._log(f"Selected folder: {directory}")

            # Count images
            image_count = self._count_images(directory)
            self._log(f"Found {image_count} image(s) to process")

    def _count_images(self, directory):
        """Count image files in directory."""
        extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
        count = 0
        for f in os.listdir(directory):
            if os.path.splitext(f.lower())[1] in extensions:
                if "_cloaked" not in f:
                    count += 1
        return count

    def _log(self, message):
        """Add message to log."""
        self.log_text.config(state="normal")
        self.log_text.insert(tk.END, message + "\n")
        self.log_text.see(tk.END)
        self.log_text.config(state="disabled")

    def _clear_log(self):
        """Clear log output."""
        self.log_text.config(state="normal")
        self.log_text.delete(1.0, tk.END)
        self.log_text.config(state="disabled")

    def _open_output(self):
        """Open output folder in file manager."""
        directory = self.input_dir.get()
        if directory and os.path.isdir(directory):
            if sys.platform == "darwin":  # macOS
                os.system(f'open "{directory}"')
            elif sys.platform == "win32":  # Windows
                os.system(f'explorer "{directory}"')
            else:  # Linux
                os.system(f'xdg-open "{directory}"')
        else:
            messagebox.showwarning("Warning", "Please select a valid folder first.")

    def _run_protection(self):
        """Run the protection process in a separate thread."""
        if self.is_running:
            messagebox.showinfo("Info", "Protection is already running.")
            return

        directory = self.input_dir.get()
        if not directory or not os.path.isdir(directory):
            messagebox.showerror("Error", "Please select a valid image folder.")
            return

        image_count = self._count_images(directory)
        if image_count == 0:
            messagebox.showerror("Error", "No images found in the selected folder.")
            return

        # Start protection in background thread
        self.is_running = True
        self.protect_btn.config(state="disabled")
        self.progress.start(10)
        self.status_var.set("Processing...")

        thread = threading.Thread(target=self._protection_thread, daemon=True)
        thread.start()

    def _protection_thread(self):
        """Background thread for running protection."""
        try:
            self._log("\n" + "="*50)
            self._log("Starting Fawkes protection...")
            self._log("="*50)

            # Build command arguments
            from fawkes.protection import Fawkes

            directory = self.input_dir.get()
            mode = self.mode.get()

            self._log(f"Mode: {mode}")
            self._log(f"Format: {self.output_format.get()}")
            self._log(f"Anti-detection: {self.anti_detection.get()}")
            self._log(f"Metadata randomization: {self.randomize_metadata.get()}")
            if self.randomize_metadata.get():
                self._log(f"Phone type: {self.phone_type.get()}")

            # Initialize Fawkes
            self._log("\nInitializing Fawkes (loading models)...")

            protector = Fawkes(
                feature_extractor="arcface_extractor_0",
                gpu="0",
                batch_size=1,
                mode=mode
            )

            # Get image paths
            import glob
            image_paths = glob.glob(os.path.join(directory, "*"))
            image_paths = [p for p in image_paths
                          if "_cloaked" not in os.path.basename(p)
                          and os.path.splitext(p.lower())[1] in
                          {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}]

            self._log(f"\nProcessing {len(image_paths)} image(s)...")

            # Set parameters based on mode
            hash_weight = 0.0
            jpeg_quality = 0
            eot_samples = 0
            lpips_weight = 0.0
            anti_detection = self.anti_detection.get()
            anti_detection_weight = 0.0 if anti_detection == 'none' else 10.0
            randomize_metadata = self.randomize_metadata.get()
            metadata_phone_type = self.phone_type.get()

            if mode == 'platform':
                hash_weight = 100.0
                jpeg_quality = 75
                eot_samples = 4
                lpips_weight = 0.5
                if anti_detection == 'none':
                    anti_detection = 'medium'
                    anti_detection_weight = 10.0

            # Run protection
            result = protector.run_protection(
                image_paths,
                format=self.output_format.get(),
                debug=False,
                hash_weight=hash_weight,
                jpeg_quality=jpeg_quality,
                eot_samples=eot_samples,
                lpips_weight=lpips_weight,
                anti_detection=anti_detection,
                anti_detection_weight=anti_detection_weight,
                randomize_metadata=randomize_metadata,
                metadata_phone_type=metadata_phone_type
            )

            if result == 1:
                self._log("\n" + "="*50)
                self._log("Protection completed successfully!")
                self._log("="*50)
                self._log(f"\nProtected images saved with '_cloaked' suffix")
                self.root.after(0, lambda: messagebox.showinfo(
                    "Success", "Photo protection completed!\n\nProtected images saved with '_cloaked' suffix."))
            elif result == 2:
                self._log("\nNo faces detected in images.")
                self.root.after(0, lambda: messagebox.showwarning(
                    "Warning", "No faces detected in the images."))
            elif result == 3:
                self._log("\nNo valid images found.")
                self.root.after(0, lambda: messagebox.showwarning(
                    "Warning", "No valid images found in the folder."))

        except Exception as e:
            self._log(f"\nError: {str(e)}")
            import traceback
            self._log(traceback.format_exc())
            self.root.after(0, lambda: messagebox.showerror("Error", f"An error occurred:\n{str(e)}"))

        finally:
            self.is_running = False
            self.root.after(0, self._protection_finished)

    def _protection_finished(self):
        """Called when protection is complete."""
        self.progress.stop()
        self.protect_btn.config(state="normal")
        self.status_var.set("Ready")


def main():
    """Launch the GUI application."""
    root = tk.Tk()

    # Try to set a nicer theme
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
