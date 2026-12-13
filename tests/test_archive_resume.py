"""
Tests for a resumed checkpoint under a smaller database.archive_size: the archive keeps
its best programs, so archive_size 1 with exploitation_ratio 1.0 draws the best program
as every island's parent
"""

from openevolve.config import DatabaseConfig
from openevolve.database import Program, ProgramDatabase


def test_a_resumed_archive_keeps_its_best_programs_up_to_archive_size(tmp_path):
    saved = ProgramDatabase(DatabaseConfig(in_memory=True, num_islands=3, archive_size=10))
    for i in range(6):
        saved.add(
            Program(id=f"p{i}", code=f"def f(): return {i}", metrics={"combined_score": i}),
            target_island=i % 3,
        )
    saved.save(str(tmp_path))
    assert len(saved.archive) > 1 and "p5" in saved.archive

    resumed = ProgramDatabase(
        DatabaseConfig(
            in_memory=True,
            num_islands=3,
            archive_size=1,
            exploration_ratio=0.0,
            exploitation_ratio=1.0,
            db_path=str(tmp_path),
        )
    )

    assert resumed.archive == {"p5"}
    for island in range(3):
        parent, _ = resumed.sample_from_island(island)
        assert parent.id == "p5"
