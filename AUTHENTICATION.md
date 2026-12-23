# Login

O app continua usando apenas usuário e senha, sem cadastro, cookies persistentes
ou serviços adicionais de identidade. A conta permanece na primeira linha de dados
da aba `Login` da planilha `Position_Control`: usuário em `A2` e senha em `B2`.
As demais linhas não são usadas, como no fluxo anterior.

## Atualização

Instale as dependências com `python -m pip install -r requirements.txt` e execute
`streamlit run main.py`. A nova dependência é `argon2-cffi==25.1.0`.

Não é necessário trocar o usuário ou a senha. No primeiro login válido, o app
substitui somente `B2` por um hash Argon2id com salt aleatório. Os acessos seguintes
verificam esse hash. A conta de serviço do Google precisa ter permissão de edição
nessa célula; se a leitura ou a migração falhar, o acesso permanece bloqueado.
O código antigo, que compara texto puro, deixa de funcionar após essa migração.

Para redefinir a senha, o administrador pode colocar a nova senha como **texto**
em `B2`; ela será novamente convertida em hash após o primeiro login válido.
Valores com zeros à esquerda devem ser armazenados como texto no Google Sheets.
Restrinja o compartilhamento da planilha e mantenha as credenciais da conta de
serviço nos secrets do Streamlit, fora do Git. Versões antigas da planilha podem
reter o valor anterior da célula.

## Comportamento

- O formulário envia os dois campos juntos, inclusive ao pressionar Enter. O
  callback lê os valores enviados diretamente de `st.session_state`, evitando
  argumentos de widgets capturados na execução anterior.
- A senha é limpa do campo e do estado da sessão após cada envio. Credenciais e
  erros internos do provedor não são exibidos na tela.
- Cinco falhas em uma janela de 60 segundos bloqueiam novas tentativas até que
  as falhas expirem. O contador é compartilhado entre sessões do mesmo processo,
  inclusive quando se muda o nome do usuário. Reiniciar o processo zera o limite;
  múltiplas réplicas exigiriam um contador externo compartilhado.
- O login é válido durante a sessão do Streamlit. O logout limpa o estado inteiro
  da sessão, incluindo resultados privados. Uma nova sessão exige novo login.
- Os dados protegidos da planilha são carregados somente após o login. Falhas
  de configuração ou comunicação não liberam acesso.

## Verificação

Execute `python -m pytest tests/test_authentication.py -q`. Os testes usam contas
fictícias, mocks do Google Sheets e o `AppTest` do Streamlit; não leem nem alteram
a planilha real.

Referências: [formulários do Streamlit](https://docs.streamlit.io/develop/concepts/architecture/forms),
[armazenamento de senhas da OWASP](https://cheatsheetseries.owasp.org/cheatsheets/Password_Storage_Cheat_Sheet.html)
e [API do argon2-cffi](https://argon2-cffi.readthedocs.io/en/stable/api.html).
