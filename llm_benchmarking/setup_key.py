"""Small local key-entry window. No Windows environment variable is created."""
from pathlib import Path
import json
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent


def save_key(value: str, path: Path) -> None:
    key = value.strip()
    if len(key) < 16 or any(character.isspace() for character in key):
        raise ValueError("Paste the complete API key, without spaces or line breaks.")
    lines = path.read_text(encoding="utf-8-sig").splitlines() if path.exists() else []
    lines = [line for line in lines if line.partition("=")[0].strip() != "OPENROUTER_API_KEY"]
    lines.append("OPENROUTER_API_KEY=" + key)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    import tkinter as tk
    from tkinter import ttk

    root = tk.Tk()
    root.title("OpenRouter key - Liar's Poker")
    root.resizable(False, False)
    root.attributes("-topmost", True)
    frame = ttk.Frame(root, padding=20)
    frame.pack()
    ttk.Label(frame, text="Paste your OpenRouter API key below.").pack(anchor="w")
    ttk.Label(frame, text="Saved as plain text in llm_benchmarking/.env (ignored by Git).\n"
                         "No Windows environment variable is created.").pack(anchor="w", pady=(6, 14))
    entry = ttk.Entry(frame, show="*", width=65)
    entry.pack(fill="x")
    message = tk.StringVar()
    ttk.Label(frame, textvariable=message).pack(anchor="w", pady=(8, 8))

    def status(value):
        local = HERE / ".local"
        local.mkdir(exist_ok=True)
        (local / "key_setup_status.json").write_text(json.dumps({"status": value}), encoding="utf-8")

    def save():
        try:
            save_key(entry.get(), HERE / ".env")
            status("saved")
        except ValueError as exc:
            message.set(str(exc))
            return
        except OSError:
            message.set("Could not save the local key file.")
            return
        entry.delete(0, "end")
        root.destroy()

    def cancel():
        status("cancelled")
        root.destroy()

    buttons = ttk.Frame(frame)
    buttons.pack(anchor="e")
    ttk.Button(buttons, text="Cancel", command=cancel).pack(side="left", padx=6)
    ttk.Button(buttons, text="Save key", command=save).pack(side="left")
    root.protocol("WM_DELETE_WINDOW", cancel)
    root.bind("<Return>", lambda event: save())
    root.after(100, entry.focus_force)
    status("waiting")
    root.mainloop()


if __name__ == "__main__":
    main()
