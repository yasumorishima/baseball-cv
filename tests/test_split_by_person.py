"""The by-person split must keep every person in one half only, and cover everyone."""
import validate_video_pose_pitching as P


def test_split_by_person_keeps_people_apart():
    person = {f"{u}_{k}": str(u) for u in range(10, 30) for k in range(1, 4 + u % 3)}
    names = list(person)
    dev, test, every = (P.split(names, h, person) for h in ("dev", "test", "all"))
    assert not {person[n] for n in dev} & {person[n] for n in test}
    assert sorted(dev + test) == sorted(names) == sorted(every)
    assert len({person[n] for n in dev}) == len({person[n] for n in test}) == 10


def test_split_by_pitch_unchanged():
    names = [f"p{i:02d}" for i in range(9)]
    assert P.split(names, "dev") == names[0::2] and P.split(names, "test") == names[1::2]
