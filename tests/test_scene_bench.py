from kxd_ops.scene_bench import embodied_scene, run_catalog


def test_scene_catalog_uses_project_predicates():
    report = run_catalog()
    assert report["physics"] == "not_run"
    assert report["passed"] == report["total"] == 4
    by_source = {item["source"]: item for item in report["scenes"]}
    aspire = next(item for item in report["scenes"] if item["scene"] == "cube_lifting:0")
    assert aspire["predicate_before"] is False
    assert aspire["predicate_after"] is True
    assert aspire["final_state"]["cube_z"] > 0.04
    embodied = by_source["EmbodiedSkills"]
    assert embodied["final_state"]["basket"] == ["alphabet soup", "tomato sauce"]
    assert embodied["attempts"]["place_soup"] == 2
    assert embodied["attempts"]["see_table"] == 1
    recorded = embodied_scene()
    assert recorded["language"] == "put both the alphabet soup and the tomato sauce in the basket"
    rpent = by_source["RPent"]
    assert rpent["environment"] == "pro"
    assert rpent["final_state"]["relations"] == [["on", "bowl", "plate"]]
