import logging
import time

import numpy as np
from filelock import FileLock
from ml_instrumentation.metadata import attach_metadata


def attach_metadata_with_retry(save_path, idx, meta, attempts: int = 14):
    # Every job in an experiment writes to one shared metadata db behind a lock
    # file on the network filesystem. When many jobs finish together, taking
    # the lock can fail with ESTALE ("Stale file handle"); unretried, that kills
    # the save loop and loses every not-yet-saved run in the job. The failure is
    # in lock acquisition, before any row is written, so retrying is safe.
    #
    # One lock object for all attempts: filelock refuses, with a RuntimeError
    # ("Deadlock"), a second FileLock on a path whose first acquire failed in
    # this thread, which turned the first retry into a crash.
    #
    # The waits grow to a minute and add up to about 10 minutes. Six attempts
    # over ~30s were not enough in E147, where hundreds of 2-minute jobs of one
    # experiment finished together and the lock errors (ENOLCK, ESTALE) outlasted
    # the retries.
    lock = FileLock(f"{save_path}.lock")
    for attempt in range(attempts):
        try:
            attach_metadata(save_path, idx, meta, lock=lock)
            return
        except OSError as e:
            if attempt == attempts - 1:
                raise
            delay = min(2**attempt, 60) + np.random.uniform(0, 5)
            logging.getLogger("exp").warning(
                f"attach_metadata failed for idx {idx} ({e}); retrying in {delay:.1f}s"
            )
            time.sleep(delay)
