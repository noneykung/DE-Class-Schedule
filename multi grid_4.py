# de_grid_search.py
import random
import time as _time
import pandas as pd
from statistics import mean, median, stdev

# ------------------------------
# 0) I/O: Load data from CSV
# ------------------------------
def load_data(room_file: str, course_file: str):
    df_rooms = pd.read_csv(room_file)
    df_courses = pd.read_csv(course_file)

    rooms = {
        row['ROOM_ID']: {
            "capacity": int(row['CAPACITY']),
            "internet": int(row['INTERNET']),
            "projector": int(row['PROJECTOR']),
            "desk_type": str(row['DESK_TYPE']).strip().lower()
        }
        for _, row in df_rooms.iterrows()
    }

    def parse_lecs(x):
        if pd.isna(x):
            return []
        # รองรับทั้ง "L_01,L_02" และ "L_01, L_02"
        return [s.strip() for s in str(x).split(",") if s.strip()]

    courses_info = {
        row['COURS_ID']: {
            "students": int(row['STUDENT']) if not pd.isna(row['STUDENT']) else 0,
            "lecturers": parse_lecs(row['LECTURERS']),
            "internet": int(row['INTERNET']),
            "projector": int(row['PROJECTOR']),
            "desk_type": str(row['DESK_TYPE']).strip().lower()
        }
        for _, row in df_courses.iterrows()
    }
    return rooms, courses_info


def load_lecturers(lect_file: str):
    """อ่าน CSV อาจารย์ → dict lecturers_info (availability/limits)"""
    DAYS = ['MON','TUE','WED','THU','FRI','SAT']
    DAY_FULL = {'MON':'Monday','TUE':'Tuesday','WED':'Wednesday','THU':'Thursday','FRI':'Friday','SAT':'Saturday'}
    TIMES = ['AM','PM']

    df = pd.read_csv(lect_file)

    def get_int(x, default=None):
        if pd.isna(x) or str(x).strip()=='':
            return default
        return int(x)

    lecturers_info = {}
    for _, row in df.iterrows():
        lect_id = str(row['LECT_ID']).strip()
        name    = str(row.get('LECT_NAME','')).strip()

        availability = {DAY_FULL[d]: {'AM':1, 'PM':1} for d in DAYS}  # default = ว่าง
        for d in DAYS:
            for t in TIMES:
                col = f'AVAIL_{d}_{t}'
                if col in df.columns:
                    availability[DAY_FULL[d]][t] = 1 if int(row[col]) == 1 else 0

        lecturers_info[lect_id] = {
            'name': name,
            'max_per_day': get_int(row.get('MAX_SLOTS_PER_DAY')),
            'max_per_week': get_int(row.get('MAX_SLOTS_PER_WEEK')),
            'availability': availability
        }
    return lecturers_info

# ------------------------------
# 1) Slot mapping: rooms-from-CSV × 2 times × Mon–Sat
# ------------------------------
def build_slot_mapping_from_rooms(rooms_dict):
    days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday']
    time_of_day = ['AM', 'PM']
    room_ids = sorted(rooms_dict.keys())

    slot_mapping = {}
    slot_id = 1
    for day in days:
        for room_id in room_ids:
            for tod in time_of_day:
                slot_code = f"SL_{slot_id:03d}"  # 3 หลัก รองรับ >99
                slot_mapping[slot_code] = {'Room': room_id, 'Day': day, 'Time': tod}
                slot_id += 1

    print(f"🧩 Rooms: {len(room_ids)} | Slots generated: {len(slot_mapping)}")
    return slot_mapping

# ------------------------------
# 2) Helpers
# ------------------------------
def wrap(value, lower=0.0, upper=1.0):
    rng = upper - lower
    return ((value - lower) % rng) + lower

def _norm_desk(x, default="lecture"):
    return str(x).strip().lower() if x is not None and str(x).strip() else default

# ------------------------------
# 3) Single DE run (อิงกติกาโค้ดหลักล่าสุด)
# ------------------------------
def run_DE(
    F, CR, seed,
    rooms, courses_info, lecturers_info, slot_mapping,
    num_individuals=10,
    max_generations=10000,
    patience=200
):
    # safety clamp สำหรับ CR ในช่วง [0,1]
    CR = max(0.0, min(1.0, CR))
    random.seed(seed)

    courses = sorted(courses_info.keys())      # ทำซ้ำได้เสถียร
    num_genes = len(courses)
    time_slots = list(slot_mapping.keys())

    def map_to_slot(x):
        idx = int(x * len(time_slots))
        return time_slots[min(idx, len(time_slots)-1)]

    # --- rule helpers ---
    def check_capacity(course, room):
        return courses_info[course]["students"] <= rooms[room]["capacity"]

    def check_equipment(course, room):
        ci, ri = courses_info[course], rooms[room]
        if ci["internet"] == 1 and ri["internet"] == 0:
            return False
        if ci["projector"] == 1 and ri["projector"] == 0:
            return False
        return True

    def check_desk_type(course, room):
        ci, ri = courses_info[course], rooms[room]
        course_type = _norm_desk(ci.get("desk_type"))
        room_type   = _norm_desk(ri.get("desk_type"))
        # lab ต้อง lab; lecture ใช้ได้ทั้ง lecture/lab
        return not (course_type == "lab" and room_type != "lab")

    def lecturer_is_available(lect_id: str, slot: str) -> bool:
        info = lecturers_info.get(lect_id)
        if not info:
            return True  # ถ้าไม่พบในไฟล์อาจารย์: ไม่ลงโทษ (ให้สอดคล้องกับโค้ดหลัก)
        day = slot_mapping[slot]['Day']   # 'Monday'..'Saturday'
        tod = slot_mapping[slot]['Time']  # 'AM'/'PM'
        return bool(info['availability'].get(day, {}).get(tod, 1))

    def calculate_fitness(individual):
        mapped_slots = [map_to_slot(x) for x in individual]
        penalty = 0

        # ห้องตรงวิชา + อุปกรณ์ + desk type + (NEW) lecturer availability
        for subj, slot in zip(courses, mapped_slots):
            room = slot_mapping[slot]["Room"]
            if not check_capacity(subj, room):    penalty += 1
            if not check_equipment(subj, room):   penalty += 1
            if not check_desk_type(subj, room):   penalty += 1

            # NEW: availability 0 → +1 ทุกครั้ง
            for lec in courses_info.get(subj, {}).get("lecturers", []):
                if not lecturer_is_available(lec, slot):
                    penalty += 1

        # slot conflict (หลายวิชาอยู่ slot เดียว)
        slot_counts = pd.Series(mapped_slots).value_counts()
        slot_conflict_count = int((slot_counts > 1).sum())

        # lecturer conflict (อาจารย์คนเดียวชนกันใน slot เดียว)
        lecturer_slots = {}
        for subj, slot in zip(courses, mapped_slots):
            for lec in courses_info.get(subj, {}).get("lecturers", []):
                lecturer_slots.setdefault(lec, []).append(slot)

        lecturer_conflicts = 0
        for slots in lecturer_slots.values():
            counts = pd.Series(slots).value_counts()
            lecturer_conflicts += int((counts > 1).sum())

        return penalty + slot_conflict_count + lecturer_conflicts

    # init population
    population = [[random.uniform(0, 1) for _ in range(num_genes)] for _ in range(num_individuals)]
    fitness_list = [calculate_fitness(ind) for ind in population]

    best_fitness = min(fitness_list)
    stagnation = 0
    stop_reason = "converged_to_zero"

    start_time = _time.time()
    generation = 0

    while max(fitness_list) > 0 and generation < max_generations:
        new_population, new_fitness_list = [], []

        for i in range(num_individuals):
            # mutation (DE/rand/1)
            idxs = list(range(num_individuals)); idxs.remove(i)
            r1, r2, r3 = random.sample(idxs, 3)
            mutant = [population[r1][j] + F * (population[r2][j] - population[r3][j]) for j in range(num_genes)]
            mutant = [wrap(x) for x in mutant]

            # crossover (bin) — รับประกันอย่างน้อย 1 gene จาก mutant
            trial = []
            j_rand = random.randint(0, num_genes - 1)
            for j in range(num_genes):
                if random.random() < CR or j == j_rand:
                    trial.append(mutant[j])
                else:
                    trial.append(population[i][j])

            trial_fit = calculate_fitness(trial)

            # selection
            if trial_fit <= fitness_list[i]:
                new_population.append(trial)
                new_fitness_list.append(trial_fit)
            else:
                new_population.append(population[i])
                new_fitness_list.append(fitness_list[i])

        population = new_population
        fitness_list = new_fitness_list
        generation += 1

        # early stopping: no improvement
        current_best = min(fitness_list)
        if current_best < best_fitness:
            best_fitness = current_best
            stagnation = 0
        else:
            stagnation += 1
            if stagnation >= patience:
                stop_reason = f"early_stop_no_improvement_{patience}"
                break

    end_time = _time.time()
    elapsed = end_time - start_time

    return {
        "F": F, "CR": CR, "Seed": seed,
        "Generations": generation,
        "BestFitness": min(fitness_list),
        "Time": elapsed,
        "StopReason": stop_reason
    }

# ------------------------------
# 4) Multi-seed Grid Search
# ------------------------------
def multi_seed_grid_search(F_values, CR_values, seeds, rooms, courses_info, lecturers_info, slot_mapping,
                           num_individuals=10, max_generations=8000, patience=200):
    rows = []
    raw_runs = []
    for F in F_values:
        for CR in CR_values:
            gen_list, time_list, fit_list, early_flags = [], [], [], []
            success = 0
            for s in seeds:
                res = run_DE(F=F, CR=CR, seed=s,
                             rooms=rooms, courses_info=courses_info, lecturers_info=lecturers_info,
                             slot_mapping=slot_mapping,
                             num_individuals=num_individuals,
                             max_generations=max_generations, patience=patience)
                raw_runs.append(res)
                gen_list.append(res["Generations"])
                time_list.append(res["Time"])
                fit_list.append(res["BestFitness"])
                early_flags.append(1 if "early_stop" in res["StopReason"] else 0)
                if res["BestFitness"] == 0:
                    success += 1
            n = len(seeds)
            rows.append({
                "F": F, "CR": CR,
                "mean_generations": mean(gen_list),
                "median_generations": median(gen_list),
                "std_generations": stdev(gen_list) if n > 1 else 0.0,
                "mean_time": mean(time_list),
                "median_time": median(time_list),
                "std_time": stdev(time_list) if n > 1 else 0.0,
                "mean_best_fitness": mean(fit_list),
                "median_best_fitness": median(fit_list),
                "std_best_fitness": stdev(fit_list) if n > 1 else 0.0,
                "success_rate": success / n,
                "early_stop_rate": mean(early_flags)
            })
            print(f"... Completed F={F}, CR={CR} | Success: {success}/{n}")
    return pd.DataFrame(rows), pd.DataFrame(raw_runs)

# ------------------------------
# 5) Example usage
# ------------------------------
if __name__ == "__main__":
    # --- กำหนดไฟล์ CSV ของคุณ ---
    ROOM_CSV   = r"D:\Coding\test\sencond_prototype\data\rooms.csv"    # แก้ path ตามจริง
    COURSE_CSV = r"D:\Coding\test\sencond_prototype\data\courses.csv"
    LECT_CSV   = r"D:\Coding\test\sencond_prototype\data\lecturers.csv"

    rooms, courses_info = load_data(ROOM_CSV, COURSE_CSV)
    lecturers_info = load_lecturers(LECT_CSV)
    slot_mapping = build_slot_mapping_from_rooms(rooms)

    # --- กำหนดกริดทดสอบ ---
    F_values  = [0.5, 0.8, 1.0, 1.2]      # ปรับได้ตามต้องการ
    CR_values = [0.7, 0.8, 0.9, 1.0]      # แนะนำให้อยู่ใน [0,1]
    seeds     = [42, 103, 404, 1024, 256728]

    # --- รัน Grid Search ---
    df_summary, df_runs = multi_seed_grid_search(
        F_values, CR_values, seeds,
        rooms=rooms, courses_info=courses_info, lecturers_info=lecturers_info, slot_mapping=slot_mapping,
        num_individuals=10, max_generations=8000, patience=200
    )

    print("\n=== Summary (sorted) ===")
    print(df_summary.sort_values(["success_rate", "median_time"], ascending=[False, True]))

    # --- บันทึกผล ---
    df_summary.to_excel("grid_search_summary.xlsx", index=False)
    df_runs.to_excel("grid_search_raw_runs.xlsx", index=False)
    print("\nSaved: grid_search_summary.xlsx, grid_search_raw_runs.xlsx")
