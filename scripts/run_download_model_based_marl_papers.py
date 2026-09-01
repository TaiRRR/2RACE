from __future__ import annotations

import download_model_based_marl_papers as bundle


for section in bundle.SECTIONS:
    for paper in section["papers"]:
        if paper["short"] == "M3W":
            paper["urls"] = [
                "https://proceedings.neurips.cc/paper_files/paper/2025/file/3a2d96d2eb2902043c2db705ca03e9a2-Paper-Conference.pdf",
                "https://proceedings.nips.cc/paper_files/paper/2025/file/3a2d96d2eb2902043c2db705ca03e9a2-Paper-Conference.pdf",
                "https://api2.openreview.net/pdf?id=fi24ry0BX5",
                *paper["urls"],
            ]
        elif paper["short"] == "DMAWM":
            paper["urls"] = [
                "https://api2.openreview.net/pdf?id=nYyfpPubnW",
                "https://api.openreview.net/pdf?id=nYyfpPubnW",
                *paper["urls"],
            ]


if __name__ == "__main__":
    bundle.main()
