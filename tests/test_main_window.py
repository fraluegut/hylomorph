from hylomorph.ui.main_window import MainWindow


def test_main_window_starts_with_empty_project(qtbot) -> None:  # type: ignore[no-untyped-def]
    window = MainWindow()
    qtbot.addWidget(window)

    assert window.project is not None
    assert window.project.active_chunk is not None
    assert window.windowTitle() == "Hylomorph Studio — Beyond Geometry"
