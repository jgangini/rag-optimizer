import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';

import { ragApi } from '../api';
import { SettingsPage } from './SettingsPage';

vi.mock('../api', () => ({
  ragApi: { getProviderSettings: vi.fn(), refreshProviderModels: vi.fn(), saveProviderSettings: vi.fn() },
}));

describe('SettingsPage', () => {
  it('recovers model selection after refreshing an empty catalog without saving credentials', async () => {
    const settings = {
      openai: { configured: true, masked_key: '****1234' },
      cohere: { configured: false, masked_key: null },
      calibration_advisor: {
        model: null,
        available_models: [],
        generation_model: 'gpt-5.4-nano',
        evaluation_model: 'gpt-5.4-nano',
        retry_limit: 1,
      },
    };
    vi.mocked(ragApi.getProviderSettings).mockResolvedValue(settings);
    vi.mocked(ragApi.refreshProviderModels).mockResolvedValue({
      ...settings,
      calibration_advisor: { ...settings.calibration_advisor, available_models: ['gpt-5.4-nano'] },
    });
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    render(<QueryClientProvider client={client}><SettingsPage /></QueryClientProvider>);

    fireEvent.click(screen.getByRole('button', { name: 'Agent' }));
    const refresh = await screen.findByRole('button', { name: 'Actualizar modelos' });
    const advisor = screen.getByRole('combobox', { name: 'Modelo del asesor de calibración' });
    expect(advisor).toBeDisabled();
    expect(screen.getByRole('status')).toHaveTextContent('el catálogo no devolvió modelos');
    expect(screen.queryByText(/no disponible|ya no está disponible/)).not.toBeInTheDocument();

    fireEvent.click(refresh);
    await waitFor(() => expect(advisor).toBeEnabled());
    expect(ragApi.refreshProviderModels).toHaveBeenCalledTimes(1);
    fireEvent.change(advisor, { target: { value: 'gpt-5.4-nano' } });
    expect(advisor).toHaveValue('gpt-5.4-nano');
    expect(screen.getByRole('button', { name: 'Save' })).toBeEnabled();
    expect(ragApi.saveProviderSettings).not.toHaveBeenCalled();
  });

  it('saves an API key without rendering its raw persisted value', async () => {
    vi.mocked(ragApi.getProviderSettings).mockResolvedValue({
      openai: { configured: true, masked_key: '••••1234' },
      cohere: { configured: false, masked_key: null },
      calibration_advisor: {
        model: 'gpt-5.5',
        available_models: ['gpt-5.5', 'gpt-5.6'],
        generation_model: 'gpt-5.4-nano',
        evaluation_model: 'gpt-5.4-nano',
      },
    });
    vi.mocked(ragApi.saveProviderSettings).mockResolvedValue({
      openai: { configured: true, masked_key: '••••test' },
      cohere: { configured: false, masked_key: null },
      calibration_advisor: {
        model: 'gpt-5.5',
        available_models: ['gpt-5.5', 'gpt-5.6'],
        generation_model: 'gpt-5.4-nano',
        evaluation_model: 'gpt-5.4-nano',
      },
    });
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });

    render(<QueryClientProvider client={client}><SettingsPage /></QueryClientProvider>);

    expect(await screen.findByRole('heading', { name: 'Settings' })).toBeInTheDocument();
    const openAiButton = screen.getByRole('button', { name: 'OpenAI' });
    expect(openAiButton).toHaveAttribute('aria-pressed', 'true');
    expect(openAiButton).toHaveAttribute('aria-controls', 'provider-settings-panel');
    expect(screen.getByRole('button', { name: 'Agent' })).toHaveAttribute('aria-controls', 'agent-settings-panel');
    expect(screen.queryByRole('tablist')).not.toBeInTheDocument();
    expect(screen.getByRole('region', { name: 'OpenAI API' })).toHaveAttribute('id', 'provider-settings-panel');
    const keyInput = await screen.findByLabelText('OpenAI API Key');
    expect(keyInput).toHaveAttribute('placeholder', '****1234');
    expect(screen.queryByText('Runtime')).not.toBeInTheDocument();
    fireEvent.change(keyInput, { target: { value: 'sk-local-test' } });
    fireEvent.click(screen.getByRole('button', { name: 'Save' }));

    await waitFor(() => expect(ragApi.saveProviderSettings).toHaveBeenCalledWith({ openai_api_key: 'sk-local-test' }));
    expect(screen.queryByText('sk-local-test')).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Cohere' }));
    expect(screen.getByRole('button', { name: 'Cohere' })).toHaveAttribute('aria-pressed', 'true');
    expect(screen.getByLabelText('Cohere API Key')).toBeInTheDocument();
  });

  it('saves an explicitly available calibration advisor model', async () => {
    vi.mocked(ragApi.getProviderSettings).mockResolvedValue({
      openai: { configured: true, masked_key: '****1234' },
      cohere: { configured: false, masked_key: null },
      calibration_advisor: {
        model: 'gpt-5.5',
        available_models: ['gpt-5.5', 'gpt-5.6'],
        generation_model: 'gpt-5.5',
        evaluation_model: 'gpt-5.5',
        retry_limit: 1,
      },
    });
    vi.mocked(ragApi.saveProviderSettings).mockResolvedValue({
      openai: { configured: true, masked_key: '****1234' },
      cohere: { configured: false, masked_key: null },
      calibration_advisor: {
        model: 'gpt-5.6',
        available_models: ['gpt-5.5', 'gpt-5.6'],
        generation_model: 'gpt-5.6',
        evaluation_model: 'gpt-5.5',
        retry_limit: 2,
      },
    });
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    render(<QueryClientProvider client={client}><SettingsPage /></QueryClientProvider>);

    fireEvent.click(await screen.findByRole('button', { name: 'Agent' }));
    const model = await screen.findByRole('combobox', { name: 'Modelo del asesor de calibración' });
    await waitFor(() => expect(model).toHaveValue('gpt-5.5'));
    const generator = screen.getByRole('combobox', { name: 'Generador del benchmark' });
    const judge = screen.getByRole('combobox', { name: 'Juez del benchmark' });
    const retries = screen.getByRole('combobox', { name: 'Reintentos del análisis de contexto' });
    const helpControls = [
      ['Modelo del asesor de calibración', 'calibration-advisor-model-help'],
      ['Generador del benchmark', 'benchmark-generation-model-help'],
      ['Juez del benchmark', 'benchmark-evaluation-model-help'],
      ['Reintentos del análisis de contexto', 'calibration-advisor-retry-limit-help'],
    ] as const;
    helpControls.forEach(([label, helpId]) => {
      expect(screen.getByRole('button', { name: `Ayuda sobre ${label}` })).toHaveAttribute('aria-describedby', helpId);
      expect(document.getElementById(helpId)?.textContent).toMatch(/\S/);
    });
    expect(generator).toHaveValue('gpt-5.5');
    expect(judge).toHaveValue('gpt-5.5');
    expect(retries).toHaveValue('1');
    [model, generator, judge, retries].forEach((control) => expect(control).toHaveClass('mt-1.5'));
    fireEvent.change(model, { target: { value: 'gpt-5.6' } });
    fireEvent.change(generator, { target: { value: 'gpt-5.6' } });
    fireEvent.change(retries, { target: { value: '2' } });
    fireEvent.click(screen.getByRole('button', { name: 'Save' }));

    await waitFor(() => expect(ragApi.saveProviderSettings).toHaveBeenCalledWith({
      calibration_advisor_model: 'gpt-5.6',
      benchmark_generation_model: 'gpt-5.6',
      calibration_advisor_retry_limit: 2,
    }));
  });
});
