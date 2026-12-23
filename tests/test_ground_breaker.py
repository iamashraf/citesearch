import pytest

from citesearch.ground_breaker import Breaker


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return Clock()


def tripped(clock, failures=3, open_seconds=10) -> Breaker:
    breaker = Breaker(failures, open_seconds, clock)
    for _ in range(failures):
        breaker.failure()
    return breaker


def test_it_stays_closed_below_the_failure_count(clock):
    breaker = Breaker(3, 10, clock)
    breaker.failure()
    breaker.failure()

    assert (breaker.state, breaker.admit(), breaker.opens_total) == ("closed", 0, 0)


def test_a_success_resets_the_count_of_failures_in_a_row(clock):
    breaker = Breaker(3, 10, clock)
    for outcome in (breaker.failure, breaker.failure, breaker.success, breaker.failure, breaker.failure):
        outcome()

    assert breaker.state == "closed"


def test_it_opens_at_the_failure_count_and_retry_after_is_the_seconds_left_rounded_up(clock):
    breaker = tripped(clock)
    assert (breaker.state, breaker.opens_total) == ("open", 1)
    assert breaker.admit() == 10

    clock.now += 3.2

    assert breaker.admit() == 7  # 6.8 s left


def test_a_failure_while_open_does_not_extend_it(clock):
    breaker = tripped(clock)
    clock.now += 4
    breaker.failure()  # a call admitted before it opened

    assert (breaker.admit(), breaker.opens_total) == (6, 1)


def test_after_the_open_time_it_is_half_open_and_only_one_probe_starts(clock):
    breaker = tripped(clock)
    clock.now += 10

    assert breaker.state == "half_open"
    assert breaker.admit() == 1  # no call passes: the probe is not a caller's
    assert (breaker.start_probe(), breaker.start_probe()) == (True, False)
    breaker.success()

    assert (breaker.state, breaker.admit()) == ("closed", 0)


def test_no_probe_while_open_or_closed(clock):
    assert Breaker(3, 10, clock).start_probe() is False
    assert tripped(clock).start_probe() is False


def test_a_failed_probe_opens_it_again_for_the_full_time(clock):
    breaker = tripped(clock)
    clock.now += 10
    breaker.start_probe()
    breaker.failure()

    assert (breaker.state, breaker.admit(), breaker.opens_total) == ("open", 10, 2)
