"""One training display for all SAE workers."""

from tqdm import tqdm

from slopscope.progress import ProgressRows, meter


class TrainingProgress(ProgressRows):
    def __init__(self, total: int, resumed: int, gpus: int, n_latents: int):
        super().__init__()
        self.total = total
        self.resumed = resumed
        self.n_latents = n_latents
        self.title = "Training SAEs"
        if gpus:
            self.title += f" on {gpus} GPU" + ("s" if gpus > 1 else "")
        self.trained = 0
        self.latest = None
        self._draw()

    def update(self, row: dict) -> None:
        self.latest = row
        self.trained += 1
        self._draw(force=self.interactive)

    def _lines(self, now: float, width: int) -> list[str]:
        done = self.resumed + self.trained
        elapsed = now - self.created
        remaining = self.total - done
        eta = "?" if remaining else "00:00"
        rate = ""
        if self.trained:
            seconds = elapsed / self.trained
            eta = tqdm.format_interval(seconds * remaining)
            rate = f"  ·  {seconds:.1f} s/layer"
        timing = f"{tqdm.format_interval(elapsed)} elapsed  ·  ETA {eta}{rate}"
        lines = [self.title, timing] if width < 80 else [f"{self.title}  ·  {timing}"]
        lines.append(meter("Layers", done, self.total, width))

        row = self.latest
        if row:
            fit = (
                f"L{row['layer']:02d}      R² {row['r2']:.4f}  ·  "
                f"{row['alive_latents']:,}/{self.n_latents:,} alive"
            )
            features = f"{row['n_valid_features']:,} valid  ·  {row['top_enrich']:.1f}× top lift"
            lines.extend([fit, f"         {features}"] if width < 80 else [f"{fit}  ·  {features}"])
        elif self.interactive and remaining:
            # Reserve the same rows before the first worker reports.
            lines.extend([""] * (2 if width < 80 else 1))
        return lines
