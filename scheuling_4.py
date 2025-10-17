# main_scheduler.py
import os
import random
import time
import pandas as pd

# ==============================
# 0) Load data from CSV
# ==============================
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

# ==============================
# 1) Slot mapping (rooms-from-CSV × AM/PM × Mon–Sat)
# ==============================
def build_slot_mapping_from_rooms(rooms_dict):
    days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday']
    time_of_day = ['AM', 'PM']
    room_ids = sorted(rooms_dict.keys())

    slot_mapping = {}
    slot_id = 1
    for day in days:
        for room_id in room_ids:
            for tod in time_of_day:
                slot_code = f"SL_{slot_id:03d}"  # 3 หลัก รองรับ >99 slot
                slot_mapping[slot_code] = {'Room': room_id, 'Day': day, 'Time': tod}
                slot_id += 1

    print(f"🧩 Rooms: {len(room_ids)} | Slots generated: {len(slot_mapping)}")
    return slot_mapping

# ==============================
# 2) Helpers
# ==============================
def wrap(value, lower=0.0, upper=1.0):
    rng = upper - lower
    return ((value - lower) % rng) + lower

def _norm_desk(x, default="lecture"):
    return str(x).strip().lower() if x is not None and str(x).strip() else default

# ==============================
# 3) Rule checks
# ==============================
def check_capacity(courses_info, rooms, course, room):
    return courses_info[course]["students"] <= rooms[room]["capacity"]

def check_equipment(courses_info, rooms, course, room):
    ci, ri = courses_info[course], rooms[room]
    if ci["internet"] == 1 and ri["internet"] == 0:
        return False
    if ci["projector"] == 1 and ri["projector"] == 0:
        return False
    return True

def check_desk_type(courses_info, rooms, course, room):
    ci, ri = courses_info[course], rooms[room]
    course_type = _norm_desk(ci.get("desk_type"))
    room_type   = _norm_desk(ri.get("desk_type"))
    # กติกา: lab ต้องห้อง lab; lecture ใช้ได้ทั้ง lecture/lab
    return not (course_type == "lab" and room_type != "lab")

def lecturer_is_available(lecturers_info, slot_mapping, lect_id: str, slot: str) -> bool:
    info = lecturers_info.get(lect_id)
    if not info:
        return True  # ถ้าไม่พบใน lecturers.csv → ไม่ลงโทษ (ให้ตรงกับที่คุยกัน)
    day = slot_mapping[slot]['Day']   # 'Monday'..'Saturday'
    tod = slot_mapping[slot]['Time']  # 'AM'/'PM'
    return bool(info['availability'].get(day, {}).get(tod, 1))

# ==============================
# 4) Fitness
# ==============================
def make_map_to_slot(time_slots):
    def map_to_slot(x):
        idx = int(x * len(time_slots))
        return time_slots[min(idx, len(time_slots)-1)]
    return map_to_slot

def calculate_fitness(individual, courses, map_to_slot, slot_mapping, courses_info, rooms, lecturers_info):
    mapped_slots = [map_to_slot(x) for x in individual]
    penalty = 0

    # Room suitability + equipment + desk + lecturer availability
    for subj, slot in zip(courses, mapped_slots):
        room = slot_mapping[slot]["Room"]
        if not check_capacity(courses_info, rooms, subj, room):  penalty += 1
        if not check_equipment(courses_info, rooms, subj, room): penalty += 1
        if not check_desk_type(courses_info, rooms, subj, room): penalty += 1

        for lec in courses_info.get(subj, {}).get("lecturers", []):
            if not lecturer_is_available(lecturers_info, slot_mapping, lec, slot):
                penalty += 1

    # Slot conflicts
    slot_counts = pd.Series(mapped_slots).value_counts()
    slot_conflict_count = int((slot_counts > 1).sum())

    # Lecturer conflicts (รองรับหลายอาจารย์ต่อวิชา)
    lecturer_slots = {}
    for subj, slot in zip(courses, mapped_slots):
        for lec in courses_info.get(subj, {}).get("lecturers", []):
            lecturer_slots.setdefault(lec, []).append(slot)

    lecturer_conflicts = 0
    for slots in lecturer_slots.values():
        counts = pd.Series(slots).value_counts()
        lecturer_conflicts += int((counts > 1).sum())

    return penalty + slot_conflict_count + lecturer_conflicts

# ==============================
# 5) Differential Evolution (main loop)
# ==============================
def run_DE(
    F, CR, seed,
    rooms, courses_info, lecturers_info, slot_mapping,
    num_individuals=10, patience=200, max_generations=10000, print_every=50
):
    # safety clamp สำหรับ CR ใน [0,1]
    CR = max(0.0, min(1.0, CR))
    random.seed(seed)

    courses = sorted(courses_info.keys())      # เสถียร
    num_genes = len(courses)
    time_slots = list(slot_mapping.keys())
    map_to_slot = make_map_to_slot(time_slots)

    # init population
    population = [[random.uniform(0, 1) for _ in range(num_genes)] for _ in range(num_individuals)]
    fitness_list = [calculate_fitness(ind, courses, map_to_slot, slot_mapping, courses_info, rooms, lecturers_info)
                    for ind in population]

    best_fitness = min(fitness_list)
    stagnation = 0
    reason = "converged_to_zero"

    start_time = time.time()
    generation = 0

    while max(fitness_list) > 0 and generation < max_generations:
        new_population, new_fitness_list = [], []

        for i in range(num_individuals):
            # mutation (DE/rand/1)
            idxs = list(range(num_individuals)); idxs.remove(i)
            r1, r2, r3 = random.sample(idxs, 3)
            mutant = [population[r1][j] + F * (population[r2][j] - population[r3][j]) for j in range(num_genes)]
            mutant = [wrap(x) for x in mutant]

            # crossover (bin) — อย่างน้อย 1 gene จาก mutant
            trial = []
            j_rand = random.randint(0, num_genes - 1)
            for j in range(num_genes):
                if random.random() < CR or j == j_rand:
                    trial.append(mutant[j])
                else:
                    trial.append(population[i][j])

            trial_fit = calculate_fitness(trial, courses, map_to_slot, slot_mapping, courses_info, rooms, lecturers_info)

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
                reason = f"early_stop_no_improvement_{patience}"
                break

        if print_every and generation % print_every == 0:
            print(f"Gen {generation} | best={best_fitness} | fitness_list={fitness_list}")

    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f"⛳ Stop reason: {reason} | Best fitness: {best_fitness} | Generations: {generation}")

    return population, fitness_list, courses, generation, elapsed_time, reason

# ==============================
# 6) Reporting / Export
# ==============================
def export_room_and_lecturer_excels(room_usage_df, room_excel_path, lecturer_excel_path):
    with pd.ExcelWriter(room_excel_path) as writer:
        for room in sorted(room_usage_df['Room'].unique()):
            room_usage_df[room_usage_df['Room'] == room].to_excel(writer, sheet_name=room, index=False)

    with pd.ExcelWriter(lecturer_excel_path) as writer:
        for lecturer in sorted(room_usage_df['Lecturer'].unique()):
            room_usage_df[room_usage_df['Lecturer'] == lecturer].to_excel(writer, sheet_name=lecturer, index=False)

def collect_violation_details(individual, courses, map_to_slot, slot_mapping, courses_info, rooms, lecturers_info):
    mapped_slots = [map_to_slot(x) for x in individual]
    fitness_score = calculate_fitness(individual, courses, map_to_slot, slot_mapping, courses_info, rooms, lecturers_info)
    details = []

    # รายวิชาต่อสล็อต
    for subj, slot in zip(courses, mapped_slots):
        room = slot_mapping[slot]["Room"]
        ci = courses_info.get(subj, {})
        ri = rooms.get(room, {})

        if not check_capacity(courses_info, rooms, subj, room):
            details.append({"type":"capacity_over","course":subj,"slot":slot,"room":room,
                            "message":f"{subj} นศ. {ci.get('students',0)} > ความจุ {ri.get('capacity',0)}"})
        if not check_equipment(courses_info, rooms, subj, room):
            if ci.get("internet", 0) == 1 and ri.get("internet", 0) == 0:
                details.append({"type":"equipment_internet","course":subj,"slot":slot,"room":room,
                                "message":f"{subj} ต้องการอินเทอร์เน็ต แต่ {room} ไม่มี"})
            if ci.get("projector", 0) == 1 and ri.get("projector", 0) == 0:
                details.append({"type":"equipment_projector","course":subj,"slot":slot,"room":room,
                                "message":f"{subj} ต้องการโปรเจคเตอร์ แต่ {room} ไม่มี"})
        if not check_desk_type(courses_info, rooms, subj, room):
            details.append({"type":"desk_type_mismatch","course":subj,"slot":slot,"room":room,
                            "message":f"{subj} เป็นวิชา lab แต่ {room} ไม่ใช่ห้อง lab"})

        for lec in ci.get("lecturers", []):
            if not lecturer_is_available(lecturers_info, slot_mapping, lec, slot):
                day = slot_mapping[slot]['Day']; tod = slot_mapping[slot]['Time']
                details.append({"type":"lecturer_unavailable","course":subj,"slot":slot,"room":room,"lecturer":lec,
                                "message":f"อาจารย์ {lec} ไม่ว่าง {day} {tod}"})

    # slot conflicts
    slot_to_courses = {}
    for subj, slot in zip(courses, mapped_slots):
        slot_to_courses.setdefault(slot, []).append(subj)
    for slot, subs in slot_to_courses.items():
        if len(subs) > 1:
            details.append({"type":"slot_conflict","slot":slot,"room":slot_mapping[slot]["Room"],
                            "courses":subs,"message":"หลายวิชาอยู่ slot เดียวกัน: " + ", ".join(subs)})

    # lecturer conflicts
    lecturer_slot_courses = {}
    for subj, slot in zip(courses, mapped_slots):
        for lec in courses_info.get(subj, {}).get("lecturers", []):
            lecturer_slot_courses.setdefault(lec, {}).setdefault(slot, []).append(subj)
    for lec, slot_dict in lecturer_slot_courses.items():
        for slot, subs in slot_dict.items():
            if len(subs) > 1:
                details.append({"type":"lecturer_conflict","lecturer":lec,"slot":slot,
                                "room":slot_mapping[slot]["Room"],"courses":subs,
                                "message":f"อาจารย์ {lec} ชน slot {slot}: {', '.join(subs)}"})
    return fitness_score, details

def make_violation_report(population, courses, map_to_slot, slot_mapping, courses_info, rooms, lecturers_info):
    rows = []
    for idx, ind in enumerate(population):
        name = f"Individual_{idx+1}"
        fit, dets = collect_violation_details(ind, courses, map_to_slot, slot_mapping, courses_info, rooms, lecturers_info)
        if fit == 0:
            rows.append({"Individual": name, "fitness": 0, "type": "ok", "message": "no violations"})
        else:
            for d in dets:
                rows.append({
                    "Individual": name,
                    "fitness": fit,
                    "type": d.get("type"),
                    "course": d.get("course"),
                    "slot": d.get("slot"),
                    "room": d.get("room"),
                    "lecturer": d.get("lecturer"),
                    "courses_involved": ",".join(d.get("courses", [])) if d.get("courses") else None,
                    "message": d.get("message"),
                })
    return pd.DataFrame(rows)

# ==============================
# 7) Main
# ==============================
if __name__ == "__main__":
    # ---- เปลี่ยนพาธให้ตรงเครื่องคุณ ----
    ROOM_CSV   = r"D:\Coding\test\sencond_prototype\data\rooms.csv"
    COURSE_CSV = r"D:\Coding\test\sencond_prototype\data\courses.csv"
    LECT_CSV   = r"D:\Coding\test\sencond_prototype\data\lecturers.csv"

    # ---- Output dir ----
    os.makedirs("output", exist_ok=True)
    room_excel_path      = 'output/all_room_schedules.xlsx'
    lecturer_excel_path  = 'output/all_lecturer_schedules.xlsx'
    course_slot_excel    = 'output/all_course_slot_mapping.xlsx'
    violation_report_xls = 'output/violation_report.xlsx'

    # ---- Load data ----
    rooms, courses_info = load_data(ROOM_CSV, COURSE_CSV)
    lecturers_info = load_lecturers(LECT_CSV)
    slot_mapping = build_slot_mapping_from_rooms(rooms)

    # ---- DE params ----
    SEED = 1024
    random.seed(SEED)

    num_individuals = 10
    F  = 1.0
    CR = 0.8
    PATIENCE = 500
    MAX_GEN  = 10000

    # ---- Run DE ----
    population, fitness_list, courses, generation, elapsed_time, stop_reason = run_DE(
        F, CR, SEED, rooms, courses_info, lecturers_info, slot_mapping,
        num_individuals=num_individuals, patience=PATIENCE, max_generations=MAX_GEN, print_every=50
    )

    # ---- Build dataframes ----
    time_slots = list(slot_mapping.keys())
    map_to_slot = make_map_to_slot(time_slots)

    index_names = [f'Individual_{i+1}' for i in range(num_individuals)]
    df_population_final = pd.DataFrame(population, index=index_names, columns=courses)
    df_slot_mapped = df_population_final.apply(lambda col: col.map(map_to_slot))

    # ---- Room usage (หลายอาจารย์/วิชา) ----
    room_usage_records = []
    for individual in df_slot_mapped.index:
        for subject in df_slot_mapped.columns:
            slot_code = df_slot_mapped.loc[individual, subject]
            slot_info = slot_mapping[slot_code]
            lecs = courses_info.get(subject, {}).get('lecturers', []) or ['Unknown']
            for lec in lecs:
                room_usage_records.append({
                    'Room': slot_info['Room'],
                    'Day': slot_info['Day'],
                    'Time': slot_info['Time'],
                    'Individual': individual,
                    'Subject': subject,
                    'Slot': slot_code,
                    'Lecturer': lec
                })
    room_usage_df = pd.DataFrame(room_usage_records)

    # ---- Export multi-sheet: Room & Lecturer ----
    export_room_and_lecturer_excels(room_usage_df, room_excel_path, lecturer_excel_path)

    # ---- Summary fitness/time ----
    fitness_df = pd.DataFrame({'Individual': index_names, 'Fitness': fitness_list}).set_index('Individual')
    print("🎯 Converged in Generation:", generation)
    print(f"⏱️ ใช้เวลา: {elapsed_time:.4f} วินาที")
    print(f"⛳ Stop reason: {stop_reason}")
    print("\n📊 ค่า Fitness ของประชากรสุดท้าย:")
    print(fitness_df)

    # ---- Export course→slot per vector (ไฟล์แยก) ----
    df_course_slot = df_slot_mapped.T.copy()
    df_course_slot.columns = [f'Vector_{i+1}' for i in range(num_individuals)]
    df_course_slot.insert(0, 'Course', df_course_slot.index)
    df_course_slot.to_excel(course_slot_excel, index=False)

    # ---- Violation report ----
    violation_df = make_violation_report(population, courses, map_to_slot, slot_mapping, courses_info, rooms, lecturers_info)
    violation_df.to_excel(violation_report_xls, index=False)

    # ---- Final prints ----
    print("\n✅ ส่งออกไฟล์เรียบร้อย:")
    print(f"- ตารางใช้ห้อง (หลายชีต): {room_excel_path}")
    print(f"- ตารางอาจารย์ (หลายชีต): {lecturer_excel_path}")
    print(f"- Course→Slot ต่อ Vector:  {course_slot_excel}")
    print(f"- Violation report:        {violation_report_xls}")
