"""A contrast's modalities and stimulus material, from the record's tasks (records-v4b, article 222lxq5ulrmb: an
old/new recognition task on drawings, words and letter strings), through the command."""
import json

from construct_atlas.cli import main

RECORD = {"analysis": "a1", "modality": {
    "stimulus": ["visual"], "response": ["button_press"],
    "stimuli": ["Line drawings of objects", "Line drawings of shapes in arrays", "High-frequency words",
                "Unpronounceable 4–8 letter strings", "Black stimuli on a white background"]}}
SILENT = {"analysis": "a2", "modality": {"stimulus": [], "response": [], "stimuli": []}}
FACES = {"analysis": "a3#r1", "modality": {"stimulus": ["visual", "auditory", "visual"], "response": ["none"],
                                          "stimuli": ["Fearful and neutral faces", "pure tones"]}}


def test_contrast_modality_command(tmp_path):
    ids = tmp_path / "ids.jsonl"
    ids.write_text("".join(json.dumps(r) + "\n" for r in (RECORD, SILENT, FACES)))
    main(["contrast-modality", "--identities", str(ids), "--out", str(tmp_path / "m.json")])
    assert json.loads((tmp_path / "m.json").read_text()) == {
        "a1": {"material": ["pictures", "verbal"], "stimulus": ["visual"], "response": ["button_press"]},
        "a2": {"material": [], "stimulus": [], "response": []},
        "a3#r1": {"material": ["faces"], "stimulus": ["auditory", "visual"], "response": ["none"]}}
