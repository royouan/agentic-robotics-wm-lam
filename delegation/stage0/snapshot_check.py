"""Can scene/pilot/snapshot.py save this moment? From reading that file: it stores poses of Actor attributes, articulation joints and gripper commands. It does NOT store
 (a) actors kept in lists, (b) contacts / the grip force on a held object, (c) anything of the harness (holding, hold, first, descriptions, pressed, messages, call and time budget)."""
LIST_ACTORS = {"dump_bin_bigbin", "place_bread_basket", "put_bottles_dustbin"}      # tasks whose env keeps objects in a list (grep of RoboTwin/envs)


def check(ep, i):
    """-> (eligible, reason). eligible = the PHYSICS can be restored; the harness state always needs extra code"""
    if ep["bench"] != "robotwin": return False, "libero: use the replay of branch.py"
    if ep["task"] in LIST_ACTORS: return False, "objects in a list are not saved"
    if ep["steps"][i]["hold"]: return False, "object in hand: contact not saved"
    return True, "physics ok, harness state must be added"
