# The project format

A Hylomorph project is a `.hyl` file and, next to it, a folder with the same name plus `_data`:

```
Abrevadero.hyl
Abrevadero_data/
  history.json        undo history (the states behind Edit > Undo)
  recovery.json       unsaved changes kept for a crash (only while there are some)
  references/         reference saves, one JSON per stage started
  images/ sparse/ dense/ meshes/ textures/ splats/ …   the results
  logs/               one log per stage run
```

Keep the two together: move or copy them as a pair. A project moved to another folder, drive or machine opens with all its results.

## The `.hyl` file

UTF-8 JSON, the `ProjectManifest` model in `src/hylomorph/core/project.py`:

| field | |
|---|---|
| `format_version` | an integer; see below |
| `name`, `created_at`, `modified_at` | ISO 8601 times, UTC |
| `chunks` | id → `Chunk` (`src/hylomorph/core/chunk.py`): photos, cameras, settings and the path of every result |
| `active_chunk_id` | the chunk the window shows |

### Paths

- **Inside the data folder,** a path is written as `@data/` followed by the rest with forward slashes, whatever the system: `@data/dense/fused.ply`. When the project opens, `@data` becomes the folder next to the `.hyl` file. The same applies in `history.json`, the reference saves and `recovery.json`.
- **Outside the data folder** (the photos, as you imported them), a path is written absolute, as it was. Photos that moved can be relinked.
- **Links** inside the data folder (photos gathered for COLMAP, video frames) that point into a data folder of the same name elsewhere are repaired when the project opens.

## Versions

| version | first release | change |
|---|---|---|
| 1 | 0.1.0b1 | absolute paths |
| 2 | 0.1.0b2 | paths inside the data folder as `@data/…` |

Every change to the format:

1. raises `PROJECT_FORMAT_VERSION`;
2. adds a migration to `MIGRATIONS`, a function taking a raw manifest of the previous version to the new one. A migration is never edited once released;
3. adds a fixture project of the version it leaves behind under `tests/fixtures/projects/`, which every release must open, its results found.

A project is migrated in memory when it opens and written in the current version on its next save. A project made by a newer version than the build opening it is refused, with the version it needs, and left untouched.

## Saving and recovery

- **Save** writes the `.hyl` file through a temporary file and a rename, so a failure part way leaves the previous file whole.
- **Recovery:** every two minutes, and after every step that goes into the undo history, the state with unsaved changes is written to `recovery.json`, never to the `.hyl` file. If the program ends without saving, the next opening of the project offers those changes back. Saving, or choosing not to keep them, removes the file.
- **Unsaved changes:** closing the window, starting a new project or opening another asks first.
- **Reference saves** (*File > Reference Saves…*) keep the state before each main stage. The results they name stay on disk.
