import time
from collections import deque


class BlinkTracker:

    def __init__(
        self,
        microsleep_threshold=1.5,
        close_threshold=0.22,
        open_threshold=0.25,
        long_blink_threshold=0.5,
        perclos_window=60
    ):
        

        self.close_threshold = close_threshold
        self.open_threshold = open_threshold

        self.long_blink_threshold = long_blink_threshold

        self.blink_count = 0
        self.long_blink_count = 0
        self.microsleep_threshold = microsleep_threshold

        self.max_blink_duration = 0

        self.microsleep_count = 0

        self.eye_closed = False

        self.eye_close_start = None

        self.session_start = time.time()

        self.total_closed_time = 0

        self.perclos_window = perclos_window

        self.ear_history = deque(maxlen=300)

        self.closed_history = deque()


    # ==================================
    # UPDATE
    # ==================================

    def update(self, ear):

        now = time.time()

        self.ear_history.append(ear)

        # --------------------------
        # Eye Closing
        # --------------------------

        if ear < self.close_threshold:

            if not self.eye_closed:

                self.eye_closed = True
                self.eye_close_start = now

        # --------------------------
        # Eye Opening
        # --------------------------

        elif ear > self.open_threshold:

            if self.eye_closed:

                self.eye_closed = False

                close_duration = (
                    now - self.eye_close_start
                )
                self.max_blink_duration = max(
                    self.max_blink_duration,
                    close_duration
                )
                self.total_closed_time += close_duration

                self.blink_count += 1

                if (
                    close_duration >
                    self.long_blink_threshold
                ):
                    self.long_blink_count += 1

                if close_duration > self.microsleep_threshold:

                    self.microsleep_count += 1

                self.closed_history.append(
                    (
                        now,
                        close_duration
                    )
                )

        self.cleanup(now)

        return self.get_metrics()


    # ==================================
    # CLEANUP
    # ==================================

    def cleanup(self, now):

        while (
            self.closed_history
            and
            now - self.closed_history[0][0]
            > self.perclos_window
        ):
            self.closed_history.popleft()


    # ==================================
    # BLINK RATE
    # ==================================

    def blink_rate(self):

        elapsed_minutes = (
            time.time()
            - self.session_start
        ) / 60

        if elapsed_minutes <= 0:
            return 0

        return (
            self.blink_count /
            elapsed_minutes
        )


    # ==================================
    # PERCLOS
    # ==================================

    def perclos(self):

        now = time.time()

        total_closed = 0

        for ts, duration in self.closed_history:

            if (
                now - ts
                <= self.perclos_window
            ):
                total_closed += duration

        if (
            self.eye_closed
            and
            self.eye_close_start is not None
        ):

            total_closed += (
                now - self.eye_close_start
            )

        return (
            total_closed /
            self.perclos_window
        ) * 100

    # ==================================
    # AVG EAR
    # ==================================

    def average_ear(self):

        if len(self.ear_history) == 0:
            return 0

        return sum(
            self.ear_history
        ) / len(self.ear_history)


    # ==================================
    # FATIGUE SCORE
    # ==================================

    def fatigue_score(self):

        p = self.perclos()

        score = (
            p * 1.5
            +
            self.long_blink_count * 2
            +
            self.microsleep_count * 5
        )

        return min(100, score)


    # ==================================
    # GET ALL METRICS
    # ==================================

    def get_metrics(self):

        return {

        "BlinkCount":
            self.blink_count,

        "LongBlinkCount":
            self.long_blink_count,

        "MicrosleepCount":
            self.microsleep_count,

        "MaxBlinkDuration":
            self.max_blink_duration,

        "BlinkRate":
            self.blink_rate(),

        "PERCLOS":
            self.perclos(),

        "AvgEAR":
            self.average_ear(),

        "FatigueScore":
            self.fatigue_score(),

        "EyeClosed":
            self.eye_closed
}