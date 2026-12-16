"""
Goal
-----
Toy system to simulate having (multiple) threads constantly submitting prompts to a vLLM server
(`sampler_function` is meant to be vLLM `generate_completions` that supports continuous batching)

Data/task
---------
GSM8K dataset

Notes
-----
One feeder thread reads the prompts and submits them to the pool
The pool threads only send the prompt to the vLLM server and wait
No read lock needed: only the feeder reads from the dataset

Command
-------
From the repo root
python -m tutorials.3_prompt_feeder

"""

import json
import os
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from queue import Empty, Full, Queue
from threading import Event, Lock, Thread

import torch

BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---- Utils ----
# TODO: move this to the `tutorials_utils`
class Dataset:
    def __init__(self, split: str = "train", prompt_type: str = "r1_zero.prompt"):
        assert split in ("train", "test")
        self.path = os.path.join(BASE_PATH, "data", "gsm8k", f"{split}.jsonl")
        with open(os.path.join(BASE_PATH, "src", "prompts", prompt_type)) as f:
            self.template = f.read()

        self.offset = 0
        self.n_lines_read = 0

    def read(self, n_lines=1):

        ios = []
        prompts = []

        # Seek, read, process, udpate offset
        with open(self.path, "rb") as f:
            f.seek(self.offset)

            for _ in range(n_lines):
                line = f.readline()
                if not line:
                    break
                row = json.loads(line)
                ios.append(
                    {
                        # GSM8K answers are "{rationale} #### {answer}"; keep the answer.
                        "question": row["question"],
                        "answer": row["answer"].split("####")[-1].strip(),
                    }
                )
                prompts.append(self.template.format(question=row["question"]))
                self.n_lines_read += 1

            self.offset = f.tell()

        return prompts, ios


def sampler_function(prompt, group_size: int = 4, wait_time: int = 1):

    # Get a random length + logprobs, max len = 100
    max_len = 100
    t = torch.randint(1, max_len, size=())
    logprobs = torch.randn(group_size, t)  # type: ignore

    # wait proportionally to the length
    time.sleep(float(wait_time * t / max_len))

    return (prompt, logprobs)


def feeder(stop_event, work_event, q, dataset, n_threads, max_ahead):

    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        in_flight = set()

        # Always work - until stop signal
        while not stop_event.is_set():

            # Submit while: a free thread, the work event is set, and not too far ahead
            while (
                len(in_flight) < n_threads
                and work_event.is_set()
                and len(in_flight) + q.qsize() < max_ahead
            ):
                prompt_lst, _ = dataset.read(1)
                prompt = prompt_lst[0]
                if not prompt:  # EOF
                    break
                # TODO/ QUESTION: The thread submit and continues right ?
                in_flight.add(pool.submit(sampler_function, prompt))

            # Nothing running (paused, too far ahead, or EOF): try again
            if not in_flight:
                time.sleep(0.01)
                continue

            # Wait for at least one sample, then add the done ones to the queue
            done, in_flight = wait(in_flight, timeout=0.1, return_when=FIRST_COMPLETED)
            for fut in done:
                q.put(fut.result())  # never full: max_ahead bounds the queue
                print("\nadding\n")


def run_pool():
    n_threads = 4
    max_ahead = 8  # samples in flight + in the queue
    dataset = Dataset()
    async_q = Queue()
    stop_event = Event()
    work_event = Event()

    all_data = []

    # Set the work event
    work_event.set()

    # Start the feeder - it starts the pool threads
    feeder_thread = Thread(
        target=feeder,
        args=(stop_event, work_event, async_q, dataset, n_threads, max_ahead),
    )
    feeder_thread.start()

    # Coordinator of the different threads
    for step in range(20):

        # Consume
        if step % 4 == 0:
            print(f"---{step}---")
            time.sleep(2)  # Enough time to produce ~ 8 samples
            for _ in range(3):  # 3 elements
                try:
                    all_data.append(async_q.get(timeout=5.0))
                except Empty:
                    pass
            work_event.clear()  # tell the feeder to stop submitting new work
            time.sleep(0.1)  # Stand-in for the weight sync
            work_event.set()

    # End of the for loop
    stop_event.set()
    feeder_thread.join()  # leaving the pool waits for the samples in flight

    return all_data, async_q


if __name__ == "__main__":
    all_data_ppol, final_q_pool = run_pool()
