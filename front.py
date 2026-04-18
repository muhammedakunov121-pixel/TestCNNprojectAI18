import streamlit as st
import requests
from PIL import Image
import io

st.title('MNIST Classifier')

api_url = 'http://127.0.0.1:8000/predict'

uploaded_file = st.file_uploader('Загрузите фото', type=['png', 'jpg', 'jpeg'])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption='Ваше фото', width=200)

    if st.button('Определить'):
        with st.spinner('Связываюсь с сервером..'):

            files = {'file': (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}

            try:
                response = requests.post(api_url, files=files)

                if response.status_code == 200:

                    Answer = response.json().get('Answer')
                    st.success(f'Это цифра: **{Answer}**')
                else:
                    st.error(f'Ошибка сервера: {response.status_code}')
                    st.write(response.json())
            except Exception as e:
                st.error(f'Не удалось подключиться к серверу: {e}')