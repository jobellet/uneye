// Live tab (order 20): the screen of a recording session for the experimenter.
//   * status tiles: recording time, time left in the file, tracking (valid samples of the last 10 s, eye lost now), saccade rate, sampling rate, notes. Each says its level in words, not only in colour.
//   * notes bar (while recording): type a note + Enter, or M for a numbered marker; notes go at once to <session>.notes.tsv and appear on the plot.
//   * the scrolling position and speed traces with the events as bands and the notes as dashed lines, the gaze map, the latest events and the notes.
//   * before a recording: what to do; after it: a summary of the file with buttons to open its folder and export it.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include "imgui.h"
#include "eyelive/export.hpp"
#include "eyelive/gui/session_logic.hpp"
#include "eyelive/gui/shell_ui.hpp"
#include "eyelive/gui/widgets.hpp"
#include "eyelive/gui_tab.hpp"

namespace eyelive {
namespace {
namespace fs = std::filesystem;

void open_in_file_browser(const std::string& path) {          // the folder of a file, in the system's file browser
    std::error_code ec; const fs::path p = fs::is_directory(path, ec) ? fs::path(path) : fs::path(path).parent_path(); std::string q = p.string(); std::string safe; for (char c : q) { if (c == '"') continue; safe += c; }
#if defined(_WIN32)
    const std::string cmd = "explorer \"" + safe + "\"";
#elif defined(__APPLE__)
    const std::string cmd = "open \"" + safe + "\"";
#else
    const std::string cmd = "xdg-open \"" + safe + "\" >/dev/null 2>&1 &";
#endif
    const int rc = std::system(cmd.c_str()); (void)rc;
}

class LiveTab final : public ITab {
 public:
    const char* title() const override { return "Live"; }
    int order() const override { return 20; }
    bool wants_redraw() const override { return live_; }
    void draw(IEngine& engine) override {
        gui::UiController& ui = gui::shared_ui(); const ITraceView& tr = engine.trace(); const EngineStats st = engine.stats(); live_ = st.running; const double rate = tr.info().rate_hz > 0 ? tr.info().rate_hz : 1000.0; const int64_t n = tr.size();
        const std::vector<Event>& events = ev_cache_.get(engine);
        if (st.running && !was_running_) { summary_valid_ = false; dismissed_ = false; follow_ = true; }
        if (!st.running && was_running_ && n > 0) make_summary(engine, ui);          // the session just ended
        was_running_ = st.running;
        // ---- status tiles
        const gui::SignalQuality q = gui::assess_signal(tr, events, rate); draw_tiles(st, ui, q);
        // ---- notes bar, or what to do before / after a recording
        if (st.running) draw_notes_bar(engine, ui); else if (summary_valid_ && !dismissed_) draw_summary(ui); else draw_ready(ui, n);
        // ---- view controls
        ImGui::Checkbox("follow", &follow_); ImGui::SameLine(); ImGui::SetNextItemWidth(140); ImGui::SliderFloat("window (s)", &span_, 0.2f, 60.0f, "%.1f", ImGuiSliderFlags_Logarithmic); ImGui::SameLine(); ImGui::Checkbox("speed", &show_speed_); if (engine.forecast_available()) { ImGui::SameLine(); ImGui::Checkbox("forecast +20 ms", &show_fc_); } ImGui::SameLine(); ImGui::SetNextItemWidth(110); ImGui::SliderInt("gaze map (ms)", &map_ms_, 50, 3000);
        ImGui::SameLine(); gui::help_marker("Wheel = zoom, drag = pan, double click = back to the newest data. Yellow dashed lines are your notes. M = marker, Ctrl+R = start.");
        if (follow_ && n > 0) { view_.t1 = double(n) / rate; view_.t0 = view_.t1 - double(span_); } else span_ = float(view_.t1 - view_.t0);
        // ---- plot and right column
        markers_.clear(); const auto& notes = ui.notes().notes(); const bool notes_of_this_trace = st.running || (summary_valid_ && ui.last_session() == summary_session_); if (notes_of_this_trace) for (const auto& m : notes) markers_.push_back({m.rec_s, m.text});
        const float avail_h = ImGui::GetContentRegionAvail().y; const float right_w = 330.0f; const float plot_w = std::max(200.0f, ImGui::GetContentRegionAvail().x - right_w - 12);
        ImGui::BeginGroup(); gui::PlotStyle ps; ps.show_speed = show_speed_; ps.markers = &markers_; gui::ForecastOverlay fo;
        if (show_fc_ && engine.forecast_available()) { engine.forecast_enable(true); const int64_t f0 = std::max<int64_t>(0, int64_t(std::floor(view_.t0 * rate)) - 30), f1 = std::min<int64_t>(n, int64_t(std::ceil(view_.t1 * rate)) + 2); if (f1 > f0) { engine.forecasts(f0, f1, fc_); fo.f = &fc_; fo.first = f0; ps.forecast = &fo; } }
        gui::PlotHit h = gui::draw_traces("live_plot", ImVec2(plot_w, std::max(160.0f, avail_h - 6)), tr, view_, events, -1, ps); if (h.hovered && (ImGui::IsMouseDragging(ImGuiMouseButton_Left, 3.0f) || ImGui::GetIO().MouseWheel != 0)) follow_ = false; if (h.hovered && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) follow_ = true;
        ImGui::EndGroup();
        ImGui::SameLine(); ImGui::BeginGroup(); const int64_t i1 = n, i0 = std::max<int64_t>(0, n - int64_t(map_ms_ * rate / 1000.0)); ImGui::Text("gaze (last %d ms)", map_ms_); gui::draw_gaze_map("gaze_map", ImVec2(right_w, right_w * 0.8f), tr, i0, i1, events);
        if (ImGui::BeginTabBar("side")) {
            if (ImGui::BeginTabItem("Events")) { ImGui::TextDisabled("%llu final, %llu provisional (*)", (unsigned long long)st.events_final, (unsigned long long)st.events_provisional);
                if (ImGui::BeginTable("ev", 4, ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY | ImGuiTableFlags_SizingStretchProp, ImVec2(right_w, std::max(80.0f, ImGui::GetContentRegionAvail().y - 4)))) { ImGui::TableSetupScrollFreeze(0, 1); ImGui::TableSetupColumn("time"); ImGui::TableSetupColumn("class"); ImGui::TableSetupColumn("amp (deg)"); ImGui::TableSetupColumn("ms"); ImGui::TableHeadersRow();
                    for (size_t k = events.size(); k-- > 0 && events.size() - k <= 100;) { const Event& e = events[k]; ImGui::TableNextRow(); ImGui::TableNextColumn(); ImGui::TextUnformatted(gui::format_time(double(e.onset) / rate).c_str()); ImGui::TableNextColumn(); ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(gui::class_color(e.cls)), "%s%s", gui::class_name(e.cls), e.provisional ? "*" : ""); ImGui::TableNextColumn(); if (e.cls == 1 && !e.provisional) ImGui::Text("%.2f", double(e.amplitude_deg)); else ImGui::TextDisabled("-"); ImGui::TableNextColumn(); ImGui::Text("%.0f", (e.t_offset - e.t_onset) * 1000.0); }
                    ImGui::EndTable(); }
                ImGui::EndTabItem(); }
            char nl[32]; std::snprintf(nl, sizeof nl, "Notes (%zu)###notes", notes_of_this_trace ? notes.size() : size_t(0));
            if (ImGui::BeginTabItem(nl)) {
                if (!notes_of_this_trace || notes.empty()) ImGui::TextDisabled(st.running ? "no note yet: type one above, or press M" : "notes are taken while a session records");
                else if (ImGui::BeginTable("notes", 2, ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY | ImGuiTableFlags_SizingStretchProp, ImVec2(right_w, std::max(80.0f, ImGui::GetContentRegionAvail().y - 4)))) { ImGui::TableSetupScrollFreeze(0, 1); ImGui::TableSetupColumn("time", ImGuiTableColumnFlags_WidthFixed, 64); ImGui::TableSetupColumn("note"); ImGui::TableHeadersRow();
                    for (size_t k = notes.size(); k-- > 0;) { const auto& m = notes[k]; ImGui::TableNextRow(); ImGui::TableNextColumn(); ImGui::PushID(int(k)); if (ImGui::Selectable(gui::format_time(m.rec_s).c_str(), false, ImGuiSelectableFlags_SpanAllColumns)) { follow_ = false; const double sp = view_.t1 - view_.t0; view_.t0 = m.rec_s - 0.5 * sp; view_.t1 = m.rec_s + 0.5 * sp; } ImGui::PopID(); if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s (click: show this moment)", m.wall.c_str()); ImGui::TableNextColumn(); ImGui::TextWrapped("%s", m.text.c_str()); }
                    ImGui::EndTable(); }
                ImGui::EndTabItem(); }
            ImGui::EndTabBar(); }
        ImGui::EndGroup();
    }

 private:
    void draw_tiles(const EngineStats& st, gui::UiController& ui, const gui::SignalQuality& q) {
        const int k = 6; const float sp = ImGui::GetStyle().ItemSpacing.x, w = std::max(120.0f, (ImGui::GetContentRegionAvail().x - sp * (k - 1)) / k); char b[96];
        // 1 recording
        if (st.running) gui::draw_tile("t_rec", w, "Recording", "REC " + gui::format_time(ui.elapsed_s()), gui::Level::Ok); else gui::draw_tile("t_rec", w, "Recording", summary_valid_ ? "stopped" : "ready", gui::Level::None);
        ImGui::SameLine();
        // 2 time left in the preallocated file
        { gui::Level l = gui::Level::None; std::string v; const double planned = ui.profile().duration_min * 60.0;
          if (st.running && st.capacity_s > 0) { const double left = std::max(0.0, st.capacity_s - st.recorded_s); v = gui::format_time(left) + " left"; l = left < 60 ? gui::Level::Problem : (left < 300 ? gui::Level::Check : gui::Level::Ok); }
          else { std::snprintf(b, sizeof b, "%.0f min planned", planned / 60.0); v = b; }
          if (gui::draw_tile("t_left", w, "File", v, l)) ImGui::SetTooltip("Time left in the session file (its size is fixed at the start from the planned duration of the profile). At the end the recording stops: plan a new run before."); }
        ImGui::SameLine();
        // 3 tracking
        if (gui::draw_tile("t_track", w, "Tracking", st.running || q.has_data ? q.tracking_text : "-", st.running ? q.tracking : gui::Level::None)) ImGui::SetTooltip("Share of valid samples over the last 10 s. 'eye lost' = no valid sample for 0.3 s or more: blink, head out of the box, pupil lost, tracker paused.");
        ImGui::SameLine();
        // 4 saccades
        if (gui::draw_tile("t_sacc", w, "Saccades", st.running || q.has_data ? q.saccade_text : "-", st.running ? q.saccades : gui::Level::None)) ImGui::SetTooltip("Final saccades of the last 60 s per minute (awake people make about 60-180 per minute in most tasks). None for 30 s: check the units / scale, the detector, or the participant.");
        ImGui::SameLine();
        // 5 sampling rate and lost packets
        { gui::Level l = st.running ? gui::rate_level(st.rate_hz_measured, st.rate_hz_standard) : gui::Level::None; if (st.running && st.samples == 0) { l = ui.elapsed_s() > 2 ? gui::Level::Problem : gui::Level::Check; std::snprintf(b, sizeof b, "no sample yet"); }
          else if (st.running && st.dropped_packets > 0) { std::snprintf(b, sizeof b, "%.0f Hz, %llu lost", st.rate_hz_measured, (unsigned long long)st.dropped_packets); if (l == gui::Level::Ok) l = gui::Level::Check; if (double(st.dropped_packets) > 0.01 * double(st.samples)) l = gui::Level::Problem; }
          else if (st.running) std::snprintf(b, sizeof b, "%.1f Hz", st.rate_hz_measured); else std::snprintf(b, sizeof b, "-");
          if (gui::draw_tile("t_rate", w, "Signal", b, l)) ImGui::SetTooltip("Measured sampling rate (expected %.0f Hz), lost network packets, detection latency p95 %.1f ms.", st.rate_hz_standard, st.detect_latency_ms_p95); }
        ImGui::SameLine();
        // 6 notes
        { const auto& notes = ui.notes().notes(); const bool mine = st.running || (summary_valid_ && ui.last_session() == summary_session_); std::string v = mine && !notes.empty() ? notes.back().text : (st.running ? "none yet (M)" : "-");
          if (gui::draw_tile("t_notes", w, mine && !notes.empty() ? ("Notes: " + std::to_string(notes.size())).c_str() : "Notes", v, gui::Level::None)) ImGui::SetTooltip("Notes of this session, saved at once next to the session file (.notes.tsv)."); }
    }

    void draw_notes_bar(IEngine& engine, gui::UiController& ui) {
        ImGui::SetNextItemWidth(std::max(200.0f, ImGui::GetContentRegionAvail().x - 330)); if (focus_note_) { ImGui::SetKeyboardFocusHere(); focus_note_ = false; }
        const bool enter = ImGui::InputTextWithHint("##note", "Note: type and press Enter (e.g. 'participant moved', 'recalibrated', 'block 2 starts')", note_, sizeof note_, ImGuiInputTextFlags_EnterReturnsTrue);
        ImGui::SameLine(); const bool add = ImGui::Button("Add note"); ImGui::SameLine();
        if (ImGui::Button("Marker (M)")) { std::string e; if (!ui.add_marker(engine, &e)) note_error_ = e; else note_error_.clear(); }
        if (enter || add) { std::string e; if (ui.add_note(engine, note_, &e)) { note_[0] = 0; note_error_.clear(); } else note_error_ = e; focus_note_ = enter; }
        if (!note_error_.empty()) { ImGui::SameLine(); ImGui::TextColored(ImVec4(1, 0.45f, 0.35f, 1), "%s", note_error_.c_str()); }
    }

    void draw_ready(gui::UiController& ui, int64_t n) {
        ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.13f, 0.14f, 0.17f, 1)); ImGui::BeginChild("ready", ImVec2(0, 0), ImGuiChildFlags_Borders | ImGuiChildFlags_AutoResizeY, ImGuiWindowFlags_NoScrollbar);
        ImGui::Text("Ready: profile '%s'%s%s.", ui.profile().name.c_str(), ui.participant().empty() ? ", no participant code (optional, top bar)" : (", participant " + ui.participant()).c_str(), ui.participant().empty() ? "" : (", run " + std::to_string(ui.run())).c_str());
        ImGui::PushTextWrapPos(0); ImGui::TextDisabled("Press Start recording (Ctrl+R). While recording: type notes or press M for a marker; the tiles above turn yellow or red and say what to check. %s", n > 0 ? "The traces below are the previous data." : "Before the participant arrives: Setup tab > Run checks."); ImGui::PopTextWrapPos();
        ImGui::EndChild(); ImGui::PopStyleColor();
    }

    void make_summary(IEngine& engine, gui::UiController& ui) {
        std::vector<Event> fin; n_sacc_ = n_blink_ = 0; for (const auto& e : engine.events()) if (!e.provisional) { fin.push_back(e); n_sacc_ += e.cls == 1; n_blink_ += e.cls == 2; }
        summary_ = summarize(engine.trace(), fin, ui.last_session()); summary_session_ = ui.last_session(); n_notes_ = ui.notes().notes().size(); summary_valid_ = true; dismissed_ = false; export_msg_.clear();
    }
    void draw_summary(gui::UiController& ui) {
        const SessionSummary& s = summary_; ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.11f, 0.17f, 0.13f, 1)); ImGui::BeginChild("summary", ImVec2(0, 0), ImGuiChildFlags_Borders | ImGuiChildFlags_AutoResizeY, ImGuiWindowFlags_NoScrollbar);
        ImGui::TextColored(ImVec4(0.45f, 0.9f, 0.5f, 1), "Saved"); ImGui::SameLine(); ImGui::TextUnformatted(fs::path(summary_session_).filename().string().c_str()); if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", summary_session_.c_str()); ImGui::SameLine(); ImGui::TextDisabled("in %s", fs::path(summary_session_).parent_path().string().c_str());
        ImGui::Text("%s recorded, %llu samples at %.0f Hz | %.1f %% invalid | %llu saccades (%.0f / min) | %llu blinks | %zu notes", gui::format_time(s.duration_s).c_str(), (unsigned long long)s.samples, s.rate_hz, 100.0 * s.invalid_fraction, (unsigned long long)n_sacc_, s.duration_s > 0 ? 60.0 * double(n_sacc_) / s.duration_s : 0.0, (unsigned long long)n_blink_, n_notes_);
        if (!s.warnings.empty()) { std::string w; for (const auto& x : s.warnings) w += (w.empty() ? "" : "; ") + x; ImGui::TextColored(ImVec4(1, 0.75f, 0.2f, 1), "%s", w.c_str()); } else ImGui::TextDisabled("no warning. Next file: run %d%s", ui.run(), ui.participant().empty() ? "" : (" of " + ui.participant()).c_str());
        if (ImGui::Button("Open folder")) open_in_file_browser(summary_session_); ImGui::SameLine();
        if (ImGui::Button("Export events (CSV)")) export_now(ui, gui::ExportKind::EventsCsv); ImGui::SameLine(); if (ImGui::Button("Export MAT")) export_now(ui, gui::ExportKind::Mat); ImGui::SameLine();
        if (ImGui::Button("Review this session")) { ui.set_mode(gui::Mode::Review); ui.request_tab("Review"); } ImGui::SameLine(); if (ImGui::Button("Hide")) dismissed_ = true;
        if (!export_msg_.empty()) { ImGui::SameLine(); ImGui::TextDisabled("%s", export_msg_.c_str()); }
        ImGui::EndChild(); ImGui::PopStyleColor();
    }
    void export_now(gui::UiController& ui, gui::ExportKind k) { const std::string out = gui::UiController::default_export_path(summary_session_, k); std::string e; export_msg_ = ui.export_session(summary_session_, k, out, &e) ? "written: " + fs::path(out).filename().string() : e; }

    gui::EventCache ev_cache_; std::vector<ForecastSample> fc_; std::vector<gui::PlotMarker> markers_; bool show_fc_ = false; gui::TimeView view_{0, 5}; bool follow_ = true, show_speed_ = true, live_ = false; float span_ = 5.0f; int map_ms_ = 500;
    char note_[256] = ""; bool focus_note_ = false; std::string note_error_;
    bool was_running_ = false, summary_valid_ = false, dismissed_ = false; SessionSummary summary_; std::string summary_session_, export_msg_; size_t n_notes_ = 0, n_sacc_ = 0, n_blink_ = 0;
};
static TabRegistrar reg([] { return std::make_unique<LiveTab>(); });
}  // namespace
}  // namespace eyelive
