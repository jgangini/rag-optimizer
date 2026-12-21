import { Navigate, Route, Routes } from 'react-router-dom';

import { AppShell } from './components/AppShell';
import { CalibrationPage } from './pages/CalibrationPage';
import { ChatPage } from './pages/ChatPage';
import { HomePage } from './pages/HomePage';
import { SettingsPage } from './pages/SettingsPage';

export function App() {
  return (
    <Routes>
      <Route element={<AppShell />}>
        <Route index element={<Navigate to="/home" replace />} />
        <Route path="/home" element={<HomePage />} />
        <Route path="/corpus" element={<Navigate to="/home#corpus-import" replace />} />
        <Route path="/projects" element={<Navigate to="/home#corpus-import" replace />} />
        <Route path="/chat" element={<ChatPage />} />
        <Route path="/calibration" element={<CalibrationPage />} />
        <Route path="/calibration/experiments/:experimentId" element={<Navigate to="/home#agentic-analytics" replace />} />
        <Route path="/settings" element={<SettingsPage />} />
        <Route path="*" element={<Navigate to="/home" replace />} />
      </Route>
    </Routes>
  );
}
