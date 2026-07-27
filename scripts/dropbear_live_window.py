#!/usr/bin/env python3
"""Interactive desktop window for the Dropbear raw-RGB live stream.

Frames arrive on stdin. Camera drags and robot-velocity joystick motion are
emitted as one-line commands on stdout for the simulator process.
"""

from __future__ import annotations

import argparse
import queue
import sys
import threading
import tkinter as tk

from PIL import Image, ImageTk


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--display-width", type=int, default=1200)
    parser.add_argument("--joystick-max-speed", type=float, default=0.5)
    parser.add_argument("--title", required=True)
    args = parser.parse_args()

    display_height = round(args.height * args.display_width / args.width)
    expected_bytes = args.width * args.height * 3
    frames: queue.Queue[bytes] = queue.Queue(maxsize=2)
    stopped = threading.Event()

    root = tk.Tk()
    root.title(args.title)
    root.geometry(f"{args.display_width}x{display_height}")
    root.minsize(640, 360)
    root.resizable(True, True)
    canvas = tk.Canvas(
        root,
        width=args.display_width,
        height=display_height,
        borderwidth=0,
        highlightthickness=0,
        background="#050910",
    )
    canvas.pack(fill=tk.BOTH, expand=True)
    image_item = canvas.create_image(0, 0, anchor=tk.NW)

    pad_radius = 46
    knob_radius = 8
    pad_center = {"x": 64, "y": display_height - 62}
    panel_item = canvas.create_rectangle(
        0,
        0,
        1,
        1,
        fill="#050910",
        outline="#26384f",
        width=1,
    )
    label_item = canvas.create_text(
        0,
        0,
        anchor=tk.W,
        text=f"ROBOT VELOCITY  ±{args.joystick_max_speed:.2f} m/s",
        fill="#dce6f5",
        font=("Sans", 8),
    )
    value_item = canvas.create_text(
        0,
        0,
        anchor=tk.W,
        text="vx +0.00   vy +0.00",
        fill="#9fe8ff",
        font=("Sans", 7),
    )
    pad_item = canvas.create_oval(
        0,
        0,
        1,
        1,
        fill="#17273a",
        outline="#bed2eb",
        width=1,
    )
    horizontal_axis = canvas.create_line(0, 0, 1, 1, fill="#52708f", width=1)
    vertical_axis = canvas.create_line(0, 0, 1, 1, fill="#52708f", width=1)
    direction_items = {
        direction: canvas.create_text(
            0,
            0,
            text=label,
            fill="#dcecff",
            font=("Sans", 7, "bold"),
        )
        for direction, label in (
            ("forward", "F"),
            ("left", "L"),
            ("right", "R"),
            ("back", "B"),
        )
    }
    knob_item = canvas.create_oval(
        0,
        0,
        1,
        1,
        fill="#65d9ff",
        outline="#effaff",
        width=1,
    )

    def layout_controls(canvas_height: int) -> None:
        center_x = 64
        center_y = max(76, canvas_height - 62)
        pad_center["x"] = center_x
        pad_center["y"] = center_y
        panel_top = center_y - pad_radius - 37
        canvas.coords(
            panel_item,
            8,
            panel_top,
            center_x + pad_radius + 10,
            center_y + pad_radius + 8,
        )
        canvas.coords(label_item, 14, panel_top + 11)
        canvas.coords(value_item, 14, panel_top + 25)
        canvas.coords(
            pad_item,
            center_x - pad_radius,
            center_y - pad_radius,
            center_x + pad_radius,
            center_y + pad_radius,
        )
        canvas.coords(
            horizontal_axis,
            center_x - pad_radius + 8,
            center_y,
            center_x + pad_radius - 8,
            center_y,
        )
        canvas.coords(
            vertical_axis,
            center_x,
            center_y - pad_radius + 8,
            center_x,
            center_y + pad_radius - 8,
        )
        canvas.coords(direction_items["forward"], center_x, center_y - 34)
        canvas.coords(direction_items["left"], center_x - 34, center_y)
        canvas.coords(direction_items["right"], center_x + 34, center_y)
        canvas.coords(direction_items["back"], center_x, center_y + 34)
        canvas.coords(
            knob_item,
            center_x - knob_radius,
            center_y - knob_radius,
            center_x + knob_radius,
            center_y + knob_radius,
        )

    layout_controls(display_height)

    drag = {
        "mode": None,
        "last_x": 0,
        "last_y": 0,
    }

    def in_joystick(x: int, y: int) -> bool:
        return (
            (x - pad_center["x"]) ** 2 + (y - pad_center["y"]) ** 2
            <= (pad_radius + 6) ** 2
        )

    def send_command(command: str) -> None:
        sys.stdout.write(f"{command}\n")
        sys.stdout.flush()

    def update_joystick(x: int, y: int) -> None:
        delta_x = float(x - pad_center["x"])
        delta_y = float(y - pad_center["y"])
        magnitude = (delta_x**2 + delta_y**2) ** 0.5
        if magnitude > pad_radius:
            scale = pad_radius / magnitude
            delta_x *= scale
            delta_y *= scale
        forward = -delta_y / pad_radius
        left = -delta_x / pad_radius
        canvas.coords(
            knob_item,
            pad_center["x"] + delta_x - knob_radius,
            pad_center["y"] + delta_y - knob_radius,
            pad_center["x"] + delta_x + knob_radius,
            pad_center["y"] + delta_y + knob_radius,
        )
        canvas.itemconfigure(
            value_item,
            text=(
                f"vx {forward * args.joystick_max_speed:+.2f}   "
                f"vy {left * args.joystick_max_speed:+.2f}"
            ),
        )
        send_command(f"robot_velocity {forward:.4f} {left:.4f}")

    def on_motion(event: tk.Event) -> None:
        if drag["mode"] == "joystick":
            update_joystick(int(event.x), int(event.y))
            canvas.configure(cursor="hand2")
            return
        if drag["mode"] == "camera":
            delta_x = int(event.x) - int(drag["last_x"])
            delta_y = int(event.y) - int(drag["last_y"])
            drag["last_x"] = int(event.x)
            drag["last_y"] = int(event.y)
            if delta_x != 0 or delta_y != 0:
                # Horizontal orbit follows the user's preferred drag direction.
                send_command(
                    "camera_orbit_delta "
                    f"{-0.28 * delta_x:.3f} {0.22 * delta_y:.3f}"
                )
            canvas.configure(cursor="fleur")
            return
        canvas.configure(
            cursor="hand2" if in_joystick(event.x, event.y) else ""
        )

    def on_press(event: tk.Event) -> None:
        if in_joystick(event.x, event.y):
            drag["mode"] = "joystick"
            update_joystick(int(event.x), int(event.y))
            canvas.configure(cursor="hand2")
            return
        drag["mode"] = "camera"
        drag["last_x"] = int(event.x)
        drag["last_y"] = int(event.y)
        canvas.configure(cursor="fleur")

    def on_release(_event: tk.Event) -> None:
        if drag["mode"] == "joystick":
            send_command("robot_velocity 0.0 0.0")
            canvas.coords(
                knob_item,
                pad_center["x"] - knob_radius,
                pad_center["y"] - knob_radius,
                pad_center["x"] + knob_radius,
                pad_center["y"] + knob_radius,
            )
            canvas.itemconfigure(
                value_item,
                text="vx +0.00   vy +0.00",
            )
        drag["mode"] = None
        canvas.configure(cursor="")

    def close_window(_event: tk.Event | None = None) -> None:
        stopped.set()
        root.destroy()

    canvas.bind("<Motion>", on_motion)
    canvas.bind("<Leave>", lambda _event: canvas.configure(cursor=""))
    canvas.bind("<ButtonPress-1>", on_press)
    canvas.bind("<B1-Motion>", on_motion)
    canvas.bind("<ButtonRelease-1>", on_release)
    root.bind("<Escape>", close_window)
    root.bind("q", close_window)
    root.protocol("WM_DELETE_WINDOW", close_window)

    def read_frames() -> None:
        frame_buffer = bytearray(expected_bytes)
        frame_view = memoryview(frame_buffer)
        while not stopped.is_set():
            offset = 0
            while offset < expected_bytes:
                chunk = sys.stdin.buffer.readinto(frame_view[offset:])
                if not chunk:
                    stopped.set()
                    return
                offset += chunk
            frame_bytes = bytes(frame_buffer)
            try:
                frames.put_nowait(frame_bytes)
            except queue.Full:
                try:
                    frames.get_nowait()
                except queue.Empty:
                    pass
                try:
                    frames.put_nowait(frame_bytes)
                except queue.Full:
                    pass

    threading.Thread(target=read_frames, daemon=True).start()
    photo_reference: dict[str, ImageTk.PhotoImage | None] = {"image": None}
    last_frame: dict[str, bytes | None] = {"data": None}
    redraw = {"needed": True}

    def on_resize(event: tk.Event) -> None:
        if event.widget is not canvas:
            return
        layout_controls(max(int(event.height), 1))
        redraw["needed"] = True

    canvas.bind("<Configure>", on_resize)

    def refresh() -> None:
        if stopped.is_set():
            close_window()
            return
        newest: bytes | None = None
        while True:
            try:
                newest = frames.get_nowait()
            except queue.Empty:
                break
        if newest is not None:
            last_frame["data"] = newest
            redraw["needed"] = True
        if redraw["needed"] and last_frame["data"] is not None:
            canvas_width = max(canvas.winfo_width(), 1)
            canvas_height = max(canvas.winfo_height(), 1)
            image = Image.frombytes(
                "RGB",
                (args.width, args.height),
                last_frame["data"],
            )
            scale = min(
                canvas_width / args.width,
                canvas_height / args.height,
            )
            fitted_width = max(1, round(args.width * scale))
            fitted_height = max(1, round(args.height * scale))
            if fitted_width != args.width or fitted_height != args.height:
                image = image.resize(
                    (fitted_width, fitted_height),
                    Image.Resampling.BILINEAR,
                )
            photo_reference["image"] = ImageTk.PhotoImage(image)
            image_x = (canvas_width - fitted_width) // 2
            image_y = (canvas_height - fitted_height) // 2
            canvas.coords(image_item, image_x, image_y)
            canvas.itemconfigure(
                image_item,
                image=photo_reference["image"],
            )
            canvas.tag_lower(image_item)
            redraw["needed"] = False
        root.after(10, refresh)

    root.after(0, refresh)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
