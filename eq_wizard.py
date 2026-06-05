import os
import sys
import platform
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import librosa
import typer
import questionary
from rich.console import Console, Group
from rich.panel import Panel
from rich.tree import Tree
from rich.align import Align
from rich.table import Table

# --- SILENCE DEPRECATION & AUDIOREAD WARNINGS ---
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import static_ffmpeg
static_ffmpeg.add_paths()

app = typer.Typer(rich_markup_mode="rich")
console = Console()

if getattr(sys, 'frozen', False):
    EXE_BASE_DIR = Path(sys.executable).parent
else:
    EXE_BASE_DIR = Path(__file__).parent

BASE_DIR = EXE_BASE_DIR / "EQ Wizard"
INPUT_DIR = BASE_DIR / "input"
OUTPUT_DIR = BASE_DIR / "output"

SAMPLE_RATE = 44100
UI_WIDTH = 80

TARGET_PROFILES = {
    "podcast": [
        (20, -24.0), (100, -2.0), (150, 1.5), (500, -2.0), 
        (3000, 2.0), (7000, -1.0), (16000, -12.0)
    ],
    "restoration": [
        (80, -30.0), (120, -3.0), (300, 0.0), (600, -4.0), 
        (2500, 1.0), (5000, -3.0), (10000, -20.0)
    ],
    "brightness": [
        (20, -24.0), (100, -4.0), (200, 0.0), (1500, -1.0), 
        (5000, 3.0), (10000, 2.5), (16000, -6.0)
    ]
}

PROFILE_DISPLAY_NAMES = {
    "podcast": "Podcast Warmth Mode",
    "restoration": "Audio Restoration Mode",
    "brightness": "Vocal Brightness Mode"
}

def initialize_workspace():
    for folder in [BASE_DIR, INPUT_DIR, OUTPUT_DIR]:
        folder.mkdir(parents=True, exist_ok=True)

def get_audacity_presets_path() -> Path:
    if platform.system() == "Windows":
        preset_path = Path(os.path.expandvars(r"%APPDATA%\audacity\Presets"))
        preset_path.mkdir(parents=True, exist_ok=True)
        return preset_path
    return None

def build_audacity_xml(frequencies, gains) -> str:
    root = ET.Element("filtercurve_en")
    for f, g in zip(frequencies, gains):
        ET.SubElement(root, "point", f=f"{float(f):.1f}", d=f"{float(g):.1f}")
    tree = ET.ElementTree(root)
    ET.indent(tree, space="    ", level=0)
    return ET.tostring(root, encoding="utf-8").decode("utf-8")

def scan_workspace():
    initialize_workspace()
    valid_extensions = ('.mp3', '.m4a', '.wav', '.flac')
    files = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith(valid_extensions)]
    
    header_panel = Panel(
        "[bold magenta]Wizard Workspace Initialized[/bold magenta] 🧙‍♂️✨\n"
        "Drop raw audio tracks into [yellow]EQ Wizard/input/[/yellow]\n"
        "Your Audacity XML curves will automatically generate in [green]EQ Wizard/output/[/green]",
        border_style="magenta",
        width=UI_WIDTH
    )
    
    tree = Tree(f"📁 [bold magenta]EQ Wizard/[/bold magenta]")
    input_branch = tree.add(f"📥 [bold yellow]input/[/bold yellow] ({len(files)} tracks found)")
    tree.add("📤 [bold green]output/[/bold green]")
    
    if not files:
        input_branch.add("[bold red]Empty. Add single-voice tracks to continue.[/bold red]")
        console.print(Align.center(Group(header_panel, tree), width=UI_WIDTH))
        return None

    for file in files:
        file_path = INPUT_DIR / file
        size_mb = os.path.getsize(file_path) / (1024 * 1024)
        input_branch.add(f"📄 [green]{file}[/green] [dim]({size_mb:.1f} MB)[/dim]")
        
    console.print(Align.center(Group(header_panel, tree), width=UI_WIDTH))
    return files

@app.command()
def start():
    """
    EQ Wizard - Acoustic Optimization Pipeline Interface
    """
    files = scan_workspace()
    if not files:
        standby_msg = "\n[yellow]💡 Standing by. Place an audio file in the input directory and re-run.[/yellow]\n"
        console.print(Align.center(standby_msg, width=UI_WIDTH))
        raise typer.Exit()
        
    note_msg = "\n[dim]ℹ Note: To ensure accurate wizardry, make sure tracks contain a single voice.[/dim]\n"
    console.print(Align.center(note_msg, width=UI_WIDTH))
    
    # 1. CHOOSE TRACK
    chosen_file = questionary.select(
        "Select the track to process (Use Arrow Keys, press Enter):",
        choices=files
    ).ask()

    if not chosen_file:
        console.print(Align.center("[bold red]No file selected. Halting Wizard.[/bold red]", width=UI_WIDTH))
        raise typer.Exit()

    file_path = INPUT_DIR / chosen_file
    
    # 2. LOAD & TIME SLICE
    with console.status("[bold magenta]Slicing timeline and verifying codecs...[/bold magenta]", spinner="bouncingBar"):
        total_duration = librosa.get_duration(path=str(file_path))
        
        if total_duration > 90:
            intervals = np.linspace(0, total_duration - 9, num=10)
            segments = []
            for start_time in intervals:
                seg, _ = librosa.load(str(file_path), sr=SAMPLE_RATE, mono=False, offset=start_time, duration=9)
                segments.append(seg[0] if seg.ndim > 1 else seg)
            audio_data = np.concatenate(segments)
        else:
            seg, _ = librosa.load(str(file_path), sr=SAMPLE_RATE, mono=False)
            audio_data = seg[0] if seg.ndim > 1 else seg

    # 3. CHECK FOR CLIPPING
    clipping_samples = np.sum(np.abs(audio_data) >= 0.99)
    clipping_pct = (clipping_samples / len(audio_data)) * 100

    # 4. SPECTRAL ANALYSIS
    with console.status("[bold magenta]Running vectorized FFT mapping (LTAS)...[/bold magenta]", spinner="bouncingBar"):
        intervals = librosa.effects.split(audio_data, top_db=40, frame_length=2048, hop_length=512)
        
        if len(intervals) == 0:
            console.print(Align.center("[bold red]Error: No active human speech detected in the track frames.[/bold red]", width=UI_WIDTH))
            raise typer.Exit()
            
        voiced_frames = np.concatenate([audio_data[start:end] for start, end in intervals])
            
        stft = np.abs(librosa.stft(voiced_frames, n_fft=2048, hop_length=512))
        ltas = librosa.amplitude_to_db(np.mean(stft, axis=1), ref=np.max)
        fft_freqs = librosa.fft_frequencies(sr=SAMPLE_RATE, n_fft=2048)

    # 5. INTELLIGENT PROFILE RECOMMENDATION ENGINE
    # Analyze raw frequency distribution trends to pitch the best workflow profile
    low_mask = fft_freqs < 150
    mid_high_mask = (fft_freqs >= 1000) & (fft_freqs <= 5000)
    
    low_energy = np.mean(ltas[low_mask]) if np.any(low_mask) else -100
    mid_high_energy = np.mean(ltas[mid_high_mask]) if np.any(mid_high_mask) else -100
    
    if low_energy > -22.0:
        recommended_profile = "restoration"
        rec_reason = "High sub-bass rumble or environmental mud detected"
    elif mid_high_energy < -42.0:
        recommended_profile = "brightness"
        rec_reason = "Recessed mid-range presence or muffled high-end details"
    else:
        recommended_profile = "podcast"
        rec_reason = "Balanced acoustic signature detected; standard vocal warming suggested"

    # Display the recommendation report cleanly inside the centered boundary width
    rec_box = [
        "",
        f"📋 [bold]Acoustic Diagnostic Report:[/bold]",
        f"  Acoustic Analysis: [dim]{rec_reason}.[/dim]",
        f"  Recommended target: [bold magenta]{PROFILE_DISPLAY_NAMES[recommended_profile]}[/bold magenta]",
        ""
    ]
    console.print(Align.center(Group(*rec_box), width=UI_WIDTH))

    # 6. INTERACTIVE SELECTION MENU
    profile_options = [
        questionary.Choice(
            title=f"Podcast Warmth Mode" + (" 🌟 (Recommended)" if recommended_profile == "podcast" else ""), 
            value="podcast"
        ),
        questionary.Choice(
            title=f"Audio Restoration Mode" + (" 🌟 (Recommended)" if recommended_profile == "restoration" else ""), 
            value="restoration"
        ),
        questionary.Choice(
            title=f"Vocal Brightness Mode" + (" 🌟 (Recommended)" if recommended_profile == "brightness" else ""), 
            value="brightness"
        ),
    ]

    # Map default choice selection directly to the recommended profile index row
    default_idx = 0 if recommended_profile == "podcast" else (1 if recommended_profile == "restoration" else 2)

    profile = questionary.select(
        "Select the target processing optimization curve profile:",
        choices=profile_options,
        default=profile_options[default_idx]
    ).ask()

    if not profile:
        console.print(Align.center("[bold red]No profile selected. Halting Wizard.[/bold red]", width=UI_WIDTH))
        raise typer.Exit()

    # 7. DELTA MATCHING MATRIX
    target = TARGET_PROFILES[profile]
    target_freqs, target_gains = zip(*target)
    interp_target = np.interp(fft_freqs, target_freqs, target_gains)
    
    raw_delta = interp_target - ltas
    clamped_delta = np.clip(raw_delta, -9.0, 6.0) 
    smoothed_delta = np.convolve(clamped_delta, np.ones(15)/15, mode='same')

    export_freqs = [20, 50, 100, 200, 400, 800, 1500, 3000, 5000, 8000, 12000, 16000, 20000]
    export_gains = [float(np.interp(f, fft_freqs, smoothed_delta)) for f in export_freqs]

    # 8. TWIN-EXPORT PRESENTATION ROUTING
    preset_title = f"Wizard_{profile.upper()}_{Path(chosen_file).stem}"
    xml_content = build_audacity_xml(export_freqs, export_gains)
    
    local_out_path = OUTPUT_DIR / f"{preset_title}.xml"
    local_out_path.write_text(xml_content, encoding="utf-8")
    
    audacity_folder = get_audacity_presets_path()
    injected_successfully = False
    if audacity_folder and audacity_folder.exists():
        audacity_out_path = audacity_folder / f"{preset_title}.txt"
        audacity_out_path.write_text(xml_content, encoding="utf-8")
        injected_successfully = True

    # 9. CONSTRUCT HIGH-FIDELITY GRAPHIC EQ TABLE
    eq_table = Table(
        title="\n[bold]Generated Correction Curve Layout[/bold]", 
        title_justify="left",
        box=None, 
        width=UI_WIDTH - 4,
        padding=(0, 1)
    )
    eq_table.add_column("Frequency Node", justify="right", style="dim", width=16)
    eq_table.add_column("Cuts (-9dB)         [bold white]0 dB[/bold white]         (+6dB) Boosts", justify="center", width=42)
    eq_table.add_column("Gain Delta", justify="left", width=12)

    for f, g in zip(export_freqs, export_gains):
        freq_label = f"{f} Hz" if f < 1000 else f"{f/1000:.1f} kHz"
        max_left_blocks = 18
        max_right_blocks = 12
        
        if g < 0:
            bar_len = min(int(abs(g) * 2), max_left_blocks)
            bar_graphic = "█" * bar_len
            center_slider = f"[bold magenta]{bar_graphic:>18}[/bold magenta]┼{' ' * 12}"
            gain_label = f"[bold red]{g:+.1f} dB[/bold red]"
        elif g > 0:
            bar_len = min(int(g * 2), max_right_blocks)
            bar_graphic = "█" * bar_len
            center_slider = f"{' ' * 18}┼[bold cyan]{bar_graphic:<12}[/bold cyan]"
            gain_label = f"[bold green]{g:+.1f} dB[/bold green]"
        else:
            center_slider = f"{' ' * 18}┼{' ' * 12}"
            gain_label = f"[dim]0.0 dB[/dim]"
            
        eq_table.add_row(freq_label, center_slider, gain_label)

    # 10. BUILD WRAPPED COMPONENT LIST FOR LAYOUT ALIGNMENT
    dashboard_elements = []
    dashboard_elements.append("[bold green]Processing Complete! 🎉[/bold green]")
    dashboard_elements.append("────────────────────────────────────────────────────────────────────────")
    dashboard_elements.append(f"📥 [bold]Input File:[/bold]     {chosen_file} (Left Channel Isolated)")
    dashboard_elements.append(f"💾 [bold]Target Preset:[/bold]  {PROFILE_DISPLAY_NAMES[profile]}")
    
    clipping_status = f"[bold red]High Risk ({clipping_pct:.2f}% detected)[/bold red]" if clipping_pct > 0.5 else f"Minimal ({clipping_pct:.2f}% detected)"
    dashboard_elements.append(f"🚨 [bold]Clipping Risk:[/bold]  {clipping_status}")
    
    dashboard_elements.append(eq_table)
    dashboard_elements.append("")
    
    dashboard_elements.append(f"[bold green]✓[/bold green] Local backup generated: [cyan]{local_out_path}[/cyan]")
    if injected_successfully:
        dashboard_elements.append(f"[bold green]✓[/bold green] Direct Inject Successful! Audacity preset folder updated.")
        dashboard_elements.append(f"\n🧙‍♂️ [bold magenta]Wizard Tip:[/bold magenta] Open Audacity, navigate to [yellow]Effects -> Filter Curve EQ[/yellow],")
        dashboard_elements.append(f"click [yellow]\"Manage\" -> \"Presets\"[/yellow], and your new [yellow]\"{preset_title}\"[/yellow] will be waiting for you!")
    else:
        dashboard_elements.append(f"⚠️ [yellow]Could not write direct preset to AppData folder. Please manually load the XML from the backup folder.[/yellow]")
    dashboard_elements.append("────────────────────────────────────────────────────────────────────────")

    console.print(Align.center(Group(*dashboard_elements), width=UI_WIDTH))

if __name__ == "__main__":
    app()