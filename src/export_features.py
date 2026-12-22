"""Export the notebook's encoded inputs without fitting any models."""
import pandas as pd
from openpyxl.comments import Comment

from .config import RESULTS, TASKS
from .data import task_xy


def export_features(path=RESULTS / "encoded_features.xlsx"):
    """Write one sheet per analysis with the target in the last column."""
    frames = {}
    for key in TASKS:
        X, y, _ = task_xy(key)
        frames[key] = X.assign(y=y)
    X, y, _ = task_xy("T2", with_pathogens=True)
    frames["T2P"] = X.assign(y=y)

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, frame in frames.items():
            frame.to_excel(writer, sheet_name=name, index=False, freeze_panes=(1, 0))
            sheet = writer.sheets[name]
            sheet.auto_filter.ref = sheet.dimensions
            for cell in sheet[1]:
                sheet.column_dimensions[cell.column_letter].width = max(10, len(cell.value) + 5)
            task = TASKS["T2" if name == "T2P" else name]
            sheet[1][-1].comment = Comment(
                f"Target only. 0 = {task['neg_name']}, 1 = {task['pos_name']}.", "Analysis"
            )
    return path


if __name__ == "__main__":
    print(export_features())
